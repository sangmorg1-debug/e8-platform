import torch
import torch.nn as nn
from typing import List, Tuple
from neuro_symbolic.quantization import RMSNorm

class FusedLinearCrossEntropyFunction(torch.autograd.Function):
    """
    Custom PyTorch autograd function that chunk-evaluates the Linear + CrossEntropy loss.
    Avoids materializing the massive (batch_size * seq_len, vocab_size) logit tensor.
    Bypasses high VRAM usage by computing loss and gradients chunk-by-chunk.
    """
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, bias: torch.Tensor = None, chunk_size: int = 1024) -> torch.Tensor:
        """
        x: (N, D) - output embeddings from model
        weight: (V, D) - projection weight of head
        targets: (N,) - label ids
        bias: (V,) - optional projection bias
        chunk_size: number of samples per chunk processed concurrently
        """
        N, D = x.shape
        V, _ = weight.shape
        
        ctx.save_for_backward(x, weight, targets, bias)
        ctx.chunk_size = chunk_size
        
        loss_sum = 0.0
        
        # Calculate loss chunk-by-chunk
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            
            x_chunk = x[start:end] # (C, D)
            targets_chunk = targets[start:end] # (C,)
            
            # Compute logits for the chunk only
            logits_chunk = x_chunk @ weight.t() # (C, V)
            if bias is not None:
                logits_chunk += bias
                
            # Log-sum-exp trick for stable cross entropy
            max_logits, _ = logits_chunk.max(dim=-1, keepdim=True)
            exp_logits = torch.exp(logits_chunk - max_logits)
            sum_exp = exp_logits.sum(dim=-1, keepdim=True)
            
            # Gather correct class logits
            correct_logits = logits_chunk.gather(1, targets_chunk.unsqueeze(-1))
            
            # Compute chunk loss sum
            chunk_loss = (max_logits + torch.log(sum_exp) - correct_logits).sum()
            loss_sum += chunk_loss.item()
            
        # Return average loss
        return torch.tensor(loss_sum / N, dtype=x.dtype, device=x.device)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, None]:
        x, weight, targets, bias = ctx.saved_tensors
        chunk_size = ctx.chunk_size
        
        N, D = x.shape
        V, _ = weight.shape
        
        grad_x = torch.zeros_like(x)
        grad_weight = torch.zeros_like(weight)
        grad_bias = torch.zeros_like(bias) if bias is not None else None
        
        # Scale back gradient by 1/N due to mean reduction
        grad_scale = grad_output.item() / N
        
        for start in range(0, N, chunk_size):
            end = min(start + chunk_size, N)
            
            x_chunk = x[start:end]
            targets_chunk = targets[start:end]
            
            # Compute logits for chunk
            logits_chunk = x_chunk @ weight.t()
            if bias is not None:
                logits_chunk += bias
                
            # Compute softmax probabilities
            max_logits, _ = logits_chunk.max(dim=-1, keepdim=True)
            probs = torch.exp(logits_chunk - max_logits)
            probs /= probs.sum(dim=-1, keepdim=True) # (C, V)
            
            # dL/dLogits = probs - targets_one_hot
            # Modify probabilities in-place for target class
            probs[torch.arange(probs.size(0), device=probs.device), targets_chunk] -= 1.0
            
            # Scale gradients
            probs.mul_(grad_scale)
            
            # Compute dL/dx = dL/dLogits * W
            grad_x[start:end] = probs @ weight
            
            # Accumulate dL/dW = dL/dLogits^T * x
            grad_weight.add_(probs.t() @ x_chunk)
            
            if grad_bias is not None:
                grad_bias.add_(probs.sum(dim=0))
                
        return grad_x, grad_weight, None, grad_bias, None

try:
    from neuro_symbolic.triton_kernels import FusedLinearCrossEntropyTriton
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

class FusedLinearCrossEntropy(nn.Module):
    """
    Fused Linear + CrossEntropy layer designed for memory efficiency in 6GB VRAM environments.
    Matches the functional interface of Liger's fused cross-entropy modules.
    """
    def __init__(self, d_model: int, vocab_size: int, bias: bool = False, chunk_size: int = 1024):
        super().__init__()
        self.chunk_size = chunk_size
        self.weight = nn.Parameter(torch.randn(vocab_size, d_model) * 0.02)
        if bias:
            self.bias = nn.Parameter(torch.zeros(vocab_size))
        else:
            self.register_parameter('bias', None)

    def forward(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Flatten batch and sequence dimensions if present
        if x.dim() == 3:
            B, T, D = x.shape
            x = x.view(B * T, D)
            targets = targets.view(B * T)
            
        if HAS_TRITON and x.is_cuda:
            return FusedLinearCrossEntropyTriton.apply(x, self.weight, targets, self.bias)
        else:
            return FusedLinearCrossEntropyFunction.apply(x, self.weight, targets, self.bias, self.chunk_size)

def pack_sequences(sequences: List[torch.Tensor], max_seq_len: int, pad_token_id: int = 0) -> Tuple[torch.Tensor, torch.Tensor, List[Tuple[int, int]]]:
    """
    Packs multiple shorter variable-length sequences into unified blocks of max_seq_len
    to avoid padding compute, returning packed inputs, attention masks, and sequence boundaries.
    
    Returns:
        packed_ids: (num_packed, max_seq_len) tensor
        attn_mask: (num_packed, max_seq_len, max_seq_len) block-diagonal attention mask
        boundaries: list of (start_idx, end_idx) indicating individual sequences inside each packed block.
    """
    packed_blocks = []
    current_block = []
    current_length = 0
    boundaries = []
    
    temp_boundaries = []
    
    for seq in sequences:
        n = seq.numel()
        if n > max_seq_len:
            # Truncate
            seq = seq[:max_seq_len]
            n = max_seq_len
            
        if current_length + n > max_seq_len:
            # Finalize current block
            packed_blocks.append((current_block, temp_boundaries))
            current_block = []
            temp_boundaries = []
            current_length = 0
            
        temp_boundaries.append((current_length, current_length + n))
        current_block.append(seq)
        current_length += n
        
    if current_block:
        packed_blocks.append((current_block, temp_boundaries))
        
    num_blocks = len(packed_blocks)
    packed_ids = torch.full((num_blocks, max_seq_len), pad_token_id, dtype=torch.long)
    # Block-diagonal attention mask of shape (num_blocks, max_seq_len, max_seq_len)
    # 0 = block, 1 = attend (float mask where -inf means blocked, 0.0 means attend, or boolean mask)
    attn_mask = torch.zeros((num_blocks, max_seq_len, max_seq_len), dtype=torch.bool)
    
    all_boundaries = []
    
    for b_idx, (block, bounds) in enumerate(packed_blocks):
        # Fill packed_ids
        curr_offset = 0
        for seq in block:
            n = seq.numel()
            packed_ids[b_idx, curr_offset:curr_offset+n] = seq
            curr_offset += n
            
        # Construct block-diagonal mask: tokens can only attend to tokens in the same boundary
        for start, end in bounds:
            attn_mask[b_idx, start:end, start:end] = True
            all_boundaries.append((start, end))
            
    return packed_ids, attn_mask, all_boundaries


class FusedPackedTernaryLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor, num_elements: int, shape: tuple, gamma: float, bias: torch.Tensor = None) -> torch.Tensor:
        # PyTorch fallback path
        from neuro_symbolic.quantization import unpack_ternary
        unpacked = unpack_ternary(w_packed, num_elements)
        w_effective = (unpacked * gamma).view(shape).to(dtype=x.dtype)
        
        ctx.save_for_backward(w_packed, torch.tensor(num_elements), torch.tensor(shape), torch.tensor(gamma), bias)
        ctx.orig_shape = x.shape
        
        # Linear projection
        out = torch.matmul(x, w_effective.t())
        if bias is not None:
            out += bias
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None, None]:
        w_packed, num_elements, shape_tensor, gamma_tensor, bias = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        shape = tuple(shape_tensor.tolist())
        numel = num_elements.item()
        gamma = gamma_tensor.item()
        
        from neuro_symbolic.quantization import unpack_ternary
        unpacked = unpack_ternary(w_packed, numel)
        w_effective = (unpacked * gamma).view(shape).to(dtype=grad_output.dtype)
        
        grad_output_flat = grad_output.reshape(-1, shape[0])
        grad_x_flat = torch.matmul(grad_output_flat, w_effective)
        return grad_x_flat.reshape(orig_shape), None, None, None, None, None


class FusedPackedTernaryLinear(nn.Module):
    """
    Fused Packed Ternary Linear Layer.
    Bypasses continuous latent weights and unpacks Base-3 (5 trits/byte) weight streams
    on-the-fly, either inside Triton kernels (on GPU) or via vectorized fallback.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, apply_rmsnorm: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.apply_rmsnorm = apply_rmsnorm
        self.rms_norm = RMSNorm(in_features) if apply_rmsnorm else None
        
        # Packed weights: base-3 packing requires ceil((out * in) / 5) elements
        num_weights = out_features * in_features
        packed_size = -(-num_weights // 5)
        self.register_buffer('w_packed', torch.zeros(packed_size, dtype=torch.uint8))
        self.register_buffer('gamma', torch.tensor(1.0))
        self.num_elements = num_weights
        self.shape = (out_features, in_features)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
            
    def load_packed_weights(self, w_packed: torch.Tensor, gamma: float):
        """Loads pre-packed uint8 weight bytes and scale."""
        self.w_packed.copy_(w_packed)
        self.gamma.fill_(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            from neuro_symbolic.triton_kernels import FusedPackedTernaryLinearTriton
            has_triton_packed = True
        except ImportError:
            has_triton_packed = False
            
        if has_triton_packed and x.is_cuda:
            norm_weight = self.rms_norm.weight if self.apply_rmsnorm else None
            eps = self.rms_norm.eps if self.apply_rmsnorm else 1e-6
            return FusedPackedTernaryLinearTriton.apply(
                x, self.w_packed, self.num_elements, self.shape, self.gamma.item(), 
                self.bias, norm_weight, eps
            )
        else:
            x_norm = self.rms_norm(x) if self.apply_rmsnorm else x
            return FusedPackedTernaryLinearFunction.apply(
                x_norm, self.w_packed, self.num_elements, self.shape, self.gamma.item(), self.bias
            )


class FusedPacked2BitLinearFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor, num_elements: int, shape: tuple, gamma: float, bias: torch.Tensor = None) -> torch.Tensor:
        # PyTorch fallback path
        from neuro_symbolic.quantization import unpack_2bit
        unpacked = unpack_2bit(w_packed, num_elements)
        w_effective = (unpacked * gamma).view(shape).to(dtype=x.dtype)
        
        ctx.save_for_backward(w_packed, torch.tensor(num_elements), torch.tensor(shape), torch.tensor(gamma), bias)
        ctx.orig_shape = x.shape
        
        # Linear projection
        out = torch.matmul(x, w_effective.t())
        if bias is not None:
            out += bias
        return out

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None, None]:
        w_packed, num_elements, shape_tensor, gamma_tensor, bias = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        shape = tuple(shape_tensor.tolist())
        numel = num_elements.item()
        gamma = gamma_tensor.item()
        
        from neuro_symbolic.quantization import unpack_2bit
        unpacked = unpack_2bit(w_packed, numel)
        w_effective = (unpacked * gamma).view(shape).to(dtype=grad_output.dtype)
        
        grad_output_flat = grad_output.reshape(-1, shape[0])
        grad_x_flat = torch.matmul(grad_output_flat, w_effective)
        return grad_x_flat.reshape(orig_shape), None, None, None, None, None


class FusedPacked2BitLinear(nn.Module):
    """
    Fused Packed 2-Bit Linear Layer.
    Bypasses continuous latent weights and unpacks 2-bit (4 elements/byte) weight streams
    on-the-fly, either inside Triton kernels (on GPU) or via vectorized fallback.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, apply_rmsnorm: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.apply_rmsnorm = apply_rmsnorm
        self.rms_norm = RMSNorm(in_features) if apply_rmsnorm else None
        
        # Packed weights: 2-bit packing requires ceil((out * in) / 4) elements
        num_weights = out_features * in_features
        packed_size = -(-num_weights // 4)
        self.register_buffer('w_packed', torch.zeros(packed_size, dtype=torch.uint8))
        self.register_buffer('gamma', torch.tensor(1.0))
        self.num_elements = num_weights
        self.shape = (out_features, in_features)
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
            
    def load_packed_weights(self, w_packed: torch.Tensor, gamma: float):
        """Loads pre-packed uint8 weight bytes and scale."""
        self.w_packed.copy_(w_packed)
        self.gamma.fill_(gamma)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        try:
            from neuro_symbolic.triton_kernels import FusedPacked2BitLinearTriton
            has_triton_packed = True
        except ImportError:
            has_triton_packed = False
            
        if has_triton_packed and x.is_cuda:
            norm_weight = self.rms_norm.weight if self.apply_rmsnorm else None
            eps = self.rms_norm.eps if self.apply_rmsnorm else 1e-6
            return FusedPacked2BitLinearTriton.apply(
                x, self.w_packed, self.num_elements, self.shape, self.gamma.item(), 
                self.bias, norm_weight, eps
            )
        else:
            x_norm = self.rms_norm(x) if self.apply_rmsnorm else x
            return FusedPacked2BitLinearFunction.apply(
                x_norm, self.w_packed, self.num_elements, self.shape, self.gamma.item(), self.bias
            )
