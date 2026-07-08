import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from neuro_symbolic.triton_kernels import RMSNormTriton
    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

def pack_ternary(w_quant: torch.Tensor) -> torch.Tensor:
    """
    Packs a tensor of ternary values {-1, 0, 1} into a compact uint8 buffer,
    5 trits per byte via base-3 encoding (3^5 = 243 <= 256). This is the
    actual storage format BitNet's "1.58 bits/param" claim refers to -
    BitLinear.weight itself is a full fp32 latent parameter and is never
    stored this way during training; this is for verifying/using the real
    compressed representation after training.
    """
    flat = (w_quant.flatten().to(torch.int64) + 1)  # {-1,0,1} -> {0,1,2}
    n = flat.numel()
    pad = (-n) % 5
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.int64, device=flat.device)])
    groups = flat.view(-1, 5)
    powers = torch.tensor([1, 3, 9, 27, 81], dtype=torch.int64, device=flat.device)
    byte_vals = (groups * powers).sum(dim=1)
    return byte_vals.to(torch.uint8)


def unpack_ternary(packed: torch.Tensor, num_elements: int) -> torch.Tensor:
    """Inverse of pack_ternary: reconstructs the original {-1, 0, 1} float tensor
    (flat, length num_elements) from a packed uint8 buffer."""
    vals = packed.to(torch.int64)
    trits = torch.empty((vals.numel(), 5), dtype=torch.int64, device=packed.device)
    remaining = vals.clone()
    for i in range(5):
        trits[:, i] = remaining % 3
        remaining = remaining // 3
    flat = trits.flatten()[:num_elements]
    return (flat - 1).to(torch.float32)  # {0,1,2} -> {-1,0,1}


def pack_2bit(w_quant: torch.Tensor) -> torch.Tensor:
    """
    Packs a tensor of ternary values {-1, 0, 1} into a compact uint8 buffer,
    4 elements per byte via 2-bit encoding.
    """
    flat = (w_quant.flatten().to(torch.int64) + 1)  # {-1,0,1} -> {0,1,2}
    n = flat.numel()
    pad = (-n) % 4
    if pad:
        flat = torch.cat([flat, torch.zeros(pad, dtype=torch.int64, device=flat.device)])
    groups = flat.view(-1, 4)
    shifts = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device=flat.device)
    byte_vals = (groups << shifts.unsqueeze(0)).sum(dim=1)
    return byte_vals.to(torch.uint8)


def unpack_2bit(packed: torch.Tensor, num_elements: int) -> torch.Tensor:
    """
    Inverse of pack_2bit: reconstructs the original {-1, 0, 1} float tensor
    (flat, length num_elements) from a packed uint8 buffer.
    """
    vals = packed.to(torch.int64)
    out = torch.empty((vals.numel(), 4), dtype=torch.int64, device=packed.device)
    for i in range(4):
        out[:, i] = (vals >> (i * 2)) & 3
    flat = out.flatten()[:num_elements]
    return (flat - 1).to(torch.float32)  # {0,1,2} -> {-1,0,1}


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization.
    Acts as a structural stabilizer immediately preceding quantized projections.
    """
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if HAS_TRITON and x.is_cuda:
            return RMSNormTriton.apply(x, self.weight, self.eps)
        else:
            variance = x.pow(2).mean(-1, keepdim=True)
            return x * torch.rsqrt(variance + self.eps) * self.weight

class BitLinear(nn.Module):
    """
    BitLinear (BitNet b1.58) layer that uses ternary weight states {-1, 0, 1}.
    Includes pre-projection RMSNorm, dynamic lambda scheduling, and STE.
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = False, eps: float = 1e-8,
                 use_checkpoint: bool = False, apply_rmsnorm: bool = True, scaling_mode: str = "mean",
                 use_dsq: bool = False, dsq_alpha: float = 0.5):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.use_dsq = use_dsq
        self.dsq_alpha = dsq_alpha
        # 'mean' is the original BitNet b1.58 AbsMean scheme. 'median' is the
        # BitNet b1.58 Reloaded finding: median-based gamma scaling measurably
        # improves stability specifically for small from-scratch networks.
        # Row-scaled modes keep one gamma per output row, which is useful when
        # surgically grafting ternary projections into pretrained models whose
        # rows can have very different dynamic ranges.
        assert scaling_mode in ("mean", "median", "row-mean", "row-median")
        self.scaling_mode = scaling_mode
        # When enabled, none of RMSNorm/quantize_weights/STE-blend's intermediate
        # tensors (w_scaled, w_quant, w_target, w_q, ...) are retained for backward -
        # they're recomputed from scratch during the backward pass instead. Trades
        # extra compute for memory that no longer scales with stacked layer depth.
        self.use_checkpoint = use_checkpoint

        # Latent continuous weights (shadow weights)
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * (2.0 / in_features)**0.5)

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)

        # Structural stabilizer RMSNorm - only meaningful when training a
        # BitNet-style architecture from scratch, where nothing else
        # normalizes the input before this projection. When grafting
        # BitLinear onto an already-pretrained model that already normalizes
        # around these projections (e.g. Qwen3's input_layernorm/q_norm/k_norm),
        # set apply_rmsnorm=False - otherwise lambda_t=0 silently rescales
        # the input through a norm the original model never had, breaking
        # equivalence with the original nn.Linear it's replacing.
        self.apply_rmsnorm = apply_rmsnorm
        self.rms_norm = RMSNorm(in_features) if apply_rmsnorm else None

        # Scheduling parameter lambda (t) in [0, 1]
        self.register_buffer('lambda_t', torch.tensor(1.0))

        # When True, self.weight IS the effective weight to use directly in
        # F.linear (quantize_weights()/lambda-blending are skipped entirely).
        # Used to verify real packed/compressed weights reconstruct a working
        # model: load_frozen_weight sets self.weight to an unpacked-from-bytes
        # ternary*gamma tensor, proving inference works from the actual
        # compressed representation, not just the latent fp32 training weight.
        self.frozen = False

    def set_lambda(self, val: float):
        """Sets the quantization schedule blending factor (0 = continuous, 1 = fully quantized)"""
        self.lambda_t.fill_(max(0.0, min(1.0, val)))

    def load_frozen_weight(self, effective_weight: torch.Tensor):
        """Replaces the latent weight with a precomputed effective weight
        (e.g. unpack_ternary(...) * gamma) and switches to frozen inference
        mode, bypassing quantize_weights() entirely."""
        with torch.no_grad():
            self.weight.copy_(effective_weight.view(self.weight.shape))
        self.frozen = True

    def quantize_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Quantizes the continuous latent weight into ternary weights {-1, 0, 1} and returns scale"""
        abs_weight = self.weight.abs()
        if self.scaling_mode == "median":
            gamma = abs_weight.median()
        elif self.scaling_mode == "row-mean":
            gamma = abs_weight.mean(dim=1, keepdim=True)
        elif self.scaling_mode == "row-median":
            gamma = abs_weight.median(dim=1, keepdim=True).values
        else:
            gamma = abs_weight.mean()
        # Scale weight by 1/gamma, round to nearest int, clamp to [-1, 1]
        w_scaled = self.weight / (gamma + self.eps)
        w_quant = torch.round(w_scaled).clamp(-1.0, 1.0)
        return w_quant, gamma

    def _forward_impl(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-projection RMSNorm (skipped entirely if apply_rmsnorm=False)
        x_norm = self.rms_norm(x) if self.apply_rmsnorm else x

        if self.frozen:
            w_q = self.weight
            x_proj = x_norm
        else:
            if getattr(self, "use_dsq", False):
                in_features = self.in_features
                x_flat = x_norm.reshape(-1, in_features)
                act_max = x_flat.abs().max(dim=0).values
                weight_max = self.weight.abs().max(dim=0).values
                
                alpha = getattr(self, "dsq_alpha", 0.5)
                S = (act_max + self.eps) ** alpha / ((weight_max + self.eps) ** (1.0 - alpha))
                S = S / (S.mean() + self.eps)
                
                S_x = S.view(*([1] * (x_norm.dim() - 1)), -1)
                S_w = S.view(1, -1)
                
                x_proj = x_norm / S_x
                w_latent = self.weight * S_w
            else:
                x_proj = x_norm
                w_latent = self.weight

            # Quantize latent weights
            abs_weight = w_latent.abs()
            if self.scaling_mode == "median":
                gamma = abs_weight.median()
            elif self.scaling_mode == "row-mean":
                gamma = abs_weight.mean(dim=1, keepdim=True)
            elif self.scaling_mode == "row-median":
                gamma = abs_weight.median(dim=1, keepdim=True).values
            else:
                gamma = abs_weight.mean()

            w_scaled = w_latent / (gamma + self.eps)
            w_quant = torch.round(w_scaled).clamp(-1.0, 1.0)
            w_target = w_quant * gamma
            w_q = w_latent + self.lambda_t * (w_target - w_latent).detach()

        out = F.linear(x_proj, w_q, self.bias)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and torch.is_grad_enabled():
            return checkpoint(self._forward_impl, x, use_reentrant=False)
        return self._forward_impl(x)


class BitEmbedding(nn.Module):
    """
    Quantization-Aware Training (QAT) Embedding layer.
    Snaps embedding coordinates to the E8 lattice in the forward pass during training
    using Straight-Through Estimation (STE) to propagate gradients.
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, padding_idx: int = None,
                 scaling_mode: str = "dynamic", default_scale: float = 0.02):
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.padding_idx = padding_idx
        self.scaling_mode = scaling_mode
        self.default_scale = default_scale
        
        assert embedding_dim % 8 == 0, "Embedding dimension must be a multiple of 8 for E8 quantization."
        
        self.weight = nn.Parameter(torch.randn(num_embeddings, embedding_dim) * 0.02)
        if padding_idx is not None:
            with torch.no_grad():
                self.weight[padding_idx].fill_(0.0)
                
        # Conway-Sloane quantizer (instantiated lazily during forward to get correct device)
        self.quantizer = None
        self.register_buffer('lambda_t', torch.tensor(1.0))
        self.frozen = False
        
    def set_lambda(self, val: float):
        self.lambda_t.fill_(max(0.0, min(1.0, val)))
        
    def load_frozen_weight(self, effective_weight: torch.Tensor):
        with torch.no_grad():
            self.weight.copy_(effective_weight.view(self.weight.shape))
        self.frozen = True
        
    def quantize_embeddings(self) -> tuple[torch.Tensor, float]:
        from neuro_symbolic.lattice import E8LatticeQuantizer, hadamard_rotation
        
        if self.quantizer is None or self.quantizer.roots.device != self.weight.device:
            self.quantizer = E8LatticeQuantizer(device=self.weight.device)
            
        w = self.weight
        if self.padding_idx is not None:
            # Mask padding index so it doesn't affect scale
            mask = torch.ones(self.num_embeddings, 1, device=w.device)
            mask[self.padding_idx] = 0.0
            w_for_scale = w * mask
        else:
            w_for_scale = w
            
        # Determine scale
        if self.scaling_mode == "dynamic":
            # Dynamic scale based on standard deviation
            scale = (w_for_scale.std() * 0.18).item() # Heuristic multiplier matching swept best scale
            if scale < 1e-5:
                scale = self.default_scale
        else:
            scale = self.default_scale
            
        # Snaps to E8: group into 8D, rotate, quantize, rotate back
        vocab, d_model = w.shape
        n_groups = d_model // 8
        
        x = w.view(vocab, n_groups, 8) / scale
        x_rot = hadamard_rotation(x)
        lattice_points = self.quantizer.conway_sloane_quantize(x_rot)
        
        x_reconstructed_rot = lattice_points
        x_reconstructed = hadamard_rotation(x_reconstructed_rot)
        w_quant = (x_reconstructed * scale).view(vocab, d_model)
        
        if self.padding_idx is not None:
            w_quant[self.padding_idx] = 0.0
            
        return w_quant, scale

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.frozen:
            w_q = self.weight
        else:
            # Quantize weight table
            w_quant, scale = self.quantize_embeddings()
            
            # Straight-Through Estimator blended with continuous weight via lambda_t
            w_q = self.weight + self.lambda_t * (w_quant - self.weight).detach()
            
        return F.embedding(input_ids, w_q, self.padding_idx)
