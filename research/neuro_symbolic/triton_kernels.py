import torch
import triton
import triton.language as tl
from typing import Tuple

# =====================================================================
# 1. FUSED LINEAR CROSS-ENTROPY KERNELS
# =====================================================================

@triton.jit
def fused_linear_ce_partial_kernel(
    X_ptr, W_ptr, b_ptr,
    partial_max_ptr, partial_sumexp_ptr,
    stride_x_n, stride_x_d,
    stride_w_v, stride_w_d,
    stride_p_n, stride_p_v,
    N, V, D,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
):
    # Parallelized over (row, vocab-block) instead of looping over the whole
    # vocabulary serially inside one program - mirrors the backward d-kernel's
    # grid so every vocab block gets its own GPU program.
    row_idx = tl.program_id(0)
    v_block_idx = tl.program_id(1)
    if row_idx >= N:
        return

    v_offset = v_block_idx * BLOCK_SIZE_V
    cols = v_offset + tl.arange(0, BLOCK_SIZE_V)
    mask_v = cols < V

    x_row_ptr = X_ptr + row_idx * stride_x_n
    logit_chunk = tl.zeros([BLOCK_SIZE_V], dtype=tl.float32)

    # Chunk over D too: a full (BLOCK_SIZE_V, D) tile in registers spills badly
    # once D is in the hundreds, so accumulate the dot product in small slices.
    for d_offset in range(0, D, BLOCK_SIZE_D):
        dims = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = dims < D
        x_val = tl.load(x_row_ptr + dims * stride_x_d, mask=mask_d, other=0.0)
        w_chunk_ptr = W_ptr + cols[:, None] * stride_w_v + dims[None, :] * stride_w_d
        w_val = tl.load(w_chunk_ptr, mask=mask_v[:, None] & mask_d[None, :], other=0.0)
        logit_chunk += tl.sum(x_val[None, :] * w_val, axis=1)

    if b_ptr is not None:
        bias_chunk = tl.load(b_ptr + cols, mask=mask_v, other=0.0)
        logit_chunk += bias_chunk

    # Local (per-block) log-sum-exp statistics; combined across blocks on the host.
    local_max = tl.max(tl.where(mask_v, logit_chunk, -float('inf')), axis=0)
    local_sumexp = tl.sum(tl.where(mask_v, tl.exp(logit_chunk - local_max), 0.0), axis=0)

    tl.store(partial_max_ptr + row_idx * stride_p_n + v_block_idx * stride_p_v, local_max)
    tl.store(partial_sumexp_ptr + row_idx * stride_p_n + v_block_idx * stride_p_v, local_sumexp)


@triton.jit
def fused_linear_cross_entropy_bwd_d_kernel(
    X_ptr, W_ptr, y_ptr, b_ptr, lse_ptr, d_ptr,
    grad_scale,
    stride_x_n, stride_x_d,
    stride_w_v, stride_w_d,
    stride_d_n, stride_d_v,
    N, V, D,
    BLOCK_SIZE_D: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
):
    row_idx = tl.program_id(0)
    col_block_idx = tl.program_id(1)
    
    if row_idx >= N:
        return
        
    x_row_ptr = X_ptr + row_idx * stride_x_n
    lse = tl.load(lse_ptr + row_idx)
    target = tl.load(y_ptr + row_idx)

    # Column offset
    v_offset = col_block_idx * BLOCK_SIZE_V
    cols = v_offset + tl.arange(0, BLOCK_SIZE_V)
    mask_v = cols < V

    # Compute logits: L_ij = sum_k x_ik * w_jk + b_j, chunked over D to bound
    # the (BLOCK_SIZE_V, D) tile size in registers (same fix as the forward kernel).
    logit_chunk = tl.zeros([BLOCK_SIZE_V], dtype=tl.float32)
    for d_offset in range(0, D, BLOCK_SIZE_D):
        dims = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = dims < D
        x_val = tl.load(x_row_ptr + dims * stride_x_d, mask=mask_d, other=0.0)
        w_chunk_ptr = W_ptr + cols[:, None] * stride_w_v + dims[None, :] * stride_w_d
        w_val = tl.load(w_chunk_ptr, mask=mask_v[:, None] & mask_d[None, :], other=0.0)
        logit_chunk += tl.sum(x_val[None, :] * w_val, axis=1)

    if b_ptr is not None:
        bias_chunk = tl.load(b_ptr + cols, mask=mask_v, other=0.0)
        logit_chunk += bias_chunk

    # Compute d_ij
    probs = tl.exp(logit_chunk - lse)
    target_mask = (cols == target)
    d_ij = (probs - tl.where(target_mask, 1.0, 0.0)) * grad_scale
    
    # Store to d
    d_row_ptr = d_ptr + row_idx * stride_d_n + cols * stride_d_v
    tl.store(d_row_ptr, d_ij, mask=mask_v)


class FusedLinearCrossEntropyTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, targets: torch.Tensor, bias: torch.Tensor = None) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        targets = targets.contiguous()
        if bias is not None:
            bias = bias.contiguous()
            
        N, D = x.shape
        V, _ = weight.shape

        BLOCK_SIZE_D = 64
        BLOCK_SIZE_V = 128
        num_v_blocks = triton.cdiv(V, BLOCK_SIZE_V)

        partial_max = torch.empty((N, num_v_blocks), dtype=torch.float32, device=x.device)
        partial_sumexp = torch.empty((N, num_v_blocks), dtype=torch.float32, device=x.device)

        grid = (N, num_v_blocks)
        fused_linear_ce_partial_kernel[grid](
            x, weight, bias,
            partial_max, partial_sumexp,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            partial_max.stride(0), partial_max.stride(1),
            N, V, D,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
            BLOCK_SIZE_V=BLOCK_SIZE_V,
        )

        # Combine per-block stats into a true log-sum-exp. These buffers are
        # (N, num_v_blocks) - tiny compared to the (N, V) logits we're avoiding.
        global_max = partial_max.max(dim=1).values
        global_sumexp = (partial_sumexp * torch.exp(partial_max - global_max.unsqueeze(1))).sum(dim=1)
        lse = global_max + torch.log(global_sumexp)

        # Target logit via a direct O(N*D) gather + dot - no (N, V) materialization needed.
        target_logit = (x * weight[targets]).sum(dim=1)
        if bias is not None:
            target_logit = target_logit + bias[targets]

        losses = lse - target_logit

        ctx.save_for_backward(x, weight, targets, bias, lse)
        return losses.mean()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x, weight, targets, bias, lse = ctx.saved_tensors
        N, D = x.shape
        V, _ = weight.shape
        
        grad_scale = grad_output.item() / N
        
        # Output tensor for logit gradients: d of shape (N, V)
        d = torch.empty((N, V), dtype=torch.float32, device=x.device)

        BLOCK_SIZE_D = 64
        BLOCK_SIZE_V = 128
        
        # Grid covers all rows and column blocks
        grid = (N, triton.cdiv(V, BLOCK_SIZE_V))
        fused_linear_cross_entropy_bwd_d_kernel[grid](
            x, weight, targets, bias, lse, d,
            grad_scale,
            x.stride(0), x.stride(1),
            weight.stride(0), weight.stride(1),
            d.stride(0), d.stride(1),
            N, V, D,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
            BLOCK_SIZE_V=BLOCK_SIZE_V,
        )
        
        # Compute parameter gradients via fast PyTorch matmuls (avoiding global atomics)
        grad_x = d @ weight
        grad_weight = d.t() @ x
        grad_bias = d.sum(dim=0) if bias is not None else None
        
        return grad_x, grad_weight, None, grad_bias


# =====================================================================
# 2. RMSNORM KERNELS
# =====================================================================

@triton.jit
def rmsnorm_fwd_kernel(
    X_ptr, Y_ptr, W_ptr, row_var_ptr,
    stride_x_n, stride_x_d,
    stride_y_n, stride_y_d,
    N, D, eps,
    BLOCK_SIZE_D: tl.constexpr
):
    row_idx = tl.program_id(0)
    if row_idx >= N:
        return
        
    x_row_ptr = X_ptr + row_idx * stride_x_n
    y_row_ptr = Y_ptr + row_idx * stride_y_n
    
    cols = tl.arange(0, BLOCK_SIZE_D)
    mask = cols < D
    
    x = tl.load(x_row_ptr + cols * stride_x_d, mask=mask, other=0.0)
    
    var = tl.sum(x * x, axis=0) / D
    tl.store(row_var_ptr + row_idx, var)
    
    rsqrt_var = tl.rsqrt(var + eps)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    y = x * rsqrt_var * w
    
    tl.store(y_row_ptr + cols * stride_y_d, y, mask=mask)


@triton.jit
def rmsnorm_bwd_kernel(
    X_ptr, DY_ptr, W_ptr, row_var_ptr, DX_ptr, DW_ptr,
    stride_x_n, stride_x_d,
    stride_dy_n, stride_dy_d,
    stride_dx_n, stride_dx_d,
    N, D, eps,
    BLOCK_SIZE_D: tl.constexpr
):
    row_idx = tl.program_id(0)
    if row_idx >= N:
        return
        
    x_row_ptr = X_ptr + row_idx * stride_x_n
    dy_row_ptr = DY_ptr + row_idx * stride_dy_n
    dx_row_ptr = DX_ptr + row_idx * stride_dx_n
    
    cols = tl.arange(0, BLOCK_SIZE_D)
    mask = cols < D
    
    x = tl.load(x_row_ptr + cols * stride_x_d, mask=mask, other=0.0)
    dy = tl.load(dy_row_ptr + cols * stride_dy_d, mask=mask, other=0.0)
    w = tl.load(W_ptr + cols, mask=mask, other=0.0)
    var = tl.load(row_var_ptr + row_idx)
    
    rsqrt_var = tl.rsqrt(var + eps)
    x_hat = x * rsqrt_var
    
    tl.atomic_add(DW_ptr + cols, dy * x_hat, mask=mask)
    
    dy_w = dy * w
    mean_dy_w_x_hat = tl.sum(dy_w * x_hat, axis=0) / D
    dx = rsqrt_var * (dy_w - mean_dy_w_x_hat * x_hat)
    
    tl.store(dx_row_ptr + cols * stride_dx_d, dx, mask=mask)


class RMSNormTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        x = x.contiguous()
        weight = weight.contiguous()
        
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1])
        N, D = x_2d.shape
        
        y_2d = torch.empty_like(x_2d)
        row_var = torch.empty(N, dtype=torch.float32, device=x.device)
        
        BLOCK_SIZE_D = triton.next_power_of_2(D)
        grid = (N,)
        
        rmsnorm_fwd_kernel[grid](
            x_2d, y_2d, weight, row_var,
            x_2d.stride(0), x_2d.stride(1),
            y_2d.stride(0), y_2d.stride(1),
            N, D, eps,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
        )
        
        ctx.save_for_backward(x_2d, weight, row_var)
        ctx.eps = eps
        ctx.orig_shape = orig_shape
        
        return y_2d.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, None]:
        x_2d, weight, row_var = ctx.saved_tensors
        eps = ctx.eps
        orig_shape = ctx.orig_shape
        
        grad_output_2d = grad_output.contiguous().view(-1, orig_shape[-1])
        N, D = x_2d.shape
        
        grad_x_2d = torch.empty_like(x_2d)
        grad_weight = torch.zeros_like(weight)
        
        BLOCK_SIZE_D = triton.next_power_of_2(D)
        grid = (N,)
        
        rmsnorm_bwd_kernel[grid](
            x_2d, grad_output_2d, weight, row_var, grad_x_2d, grad_weight,
            x_2d.stride(0), x_2d.stride(1),
            grad_output_2d.stride(0), grad_output_2d.stride(1),
            grad_x_2d.stride(0), grad_x_2d.stride(1),
            N, D, eps,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
        )
        
        return grad_x_2d.view(orig_shape), grad_weight, None


# =====================================================================
# 3. PACKED TERNARY GEMM KERNELS
# =====================================================================

@triton.jit
def packed_ternary_gemm_kernel(
    X_ptr, Packed_W_ptr, Out_ptr, Gamma_ptr, Bias_ptr,
    stride_x_n, stride_x_d,
    stride_out_n, stride_out_v,
    N, V, D,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_v = tl.program_id(1)
    
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N
    
    offs_v = pid_v * BLOCK_SIZE_V + tl.arange(0, BLOCK_SIZE_V)
    mask_v = offs_v < V
    
    gamma = tl.load(Gamma_ptr)
    
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_V), dtype=tl.float32)
    
    for d_offset in range(0, D, BLOCK_SIZE_D):
        offs_d = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offs_d < D
        
        x_ptrs = X_ptr + offs_n[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
        x_tile = tl.load(x_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        
        # Weight coordinates before packing are of shape (V, D).
        # We index elements flat as: idx = v * D + d
        flat_idx = offs_v[:, None] * D + offs_d[None, :]
        # Multiply-shift replaces GPU integer division (flat_idx // 5), which is a
        # multi-cycle stall on every warp lane.  Magic derivation:
        #   floor(n / 5) = floor(n * ceil(2^34 / 5) / 2^34)
        #   ceil(2^34 / 5) = ceil(3435973836.8) = 3435973837  (0xCCCCCCCD)
        # Valid for 0 <= n < 2^29.  The largest flat_idx per tile is
        # BLOCK_SIZE_V * D <= 128 * 4096 = 524288 << 2^29, so this is safe.
        flat_idx_i64 = flat_idx.to(tl.int64)
        byte_idx = (flat_idx_i64 * 3435973837) >> 34
        # Recover remainder via one multiply-subtract instead of a second division.
        trit_idx = (flat_idx_i64 - byte_idx * 5).to(tl.int32)
        
        w_packed = tl.load(Packed_W_ptr + byte_idx, mask=mask_v[:, None] & mask_d[None, :], other=0)
        w_packed_int = w_packed.to(tl.int64)
        
        is_0 = (trit_idx == 0)
        is_1 = (trit_idx == 1)
        is_2 = (trit_idx == 2)
        is_3 = (trit_idx == 3)
        
        power = tl.where(is_0, 1, 
                tl.where(is_1, 3, 
                tl.where(is_2, 9, 
                tl.where(is_3, 27, 81))))
        
        w_trit = (w_packed_int // power) % 3
        w_val = (w_trit - 1).to(tl.float32) * gamma
        
        accumulator += tl.dot(x_tile.to(tl.float32), tl.trans(w_val))
        
    if Bias_ptr is not None:
        bias = tl.load(Bias_ptr + offs_v, mask=mask_v, other=0.0)
        accumulator += bias[None, :]
        
    out_ptrs = Out_ptr + offs_n[:, None] * stride_out_n + offs_v[None, :] * stride_out_v
    tl.store(out_ptrs, accumulator, mask=mask_n[:, None] & mask_v[None, :])


@triton.jit
def fused_rmsnorm_ternary_gemm_kernel(
    X_ptr, Packed_W_ptr, Out_ptr, Gamma_ptr, Bias_ptr, Rsqrt_Var_ptr, W_Norm_ptr,
    stride_x_n, stride_x_d,
    stride_out_n, stride_out_v,
    N, V, D,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    HAS_RMSNORM: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_v = tl.program_id(1)
    
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N
    
    offs_v = pid_v * BLOCK_SIZE_V + tl.arange(0, BLOCK_SIZE_V)
    mask_v = offs_v < V
    
    gamma = tl.load(Gamma_ptr)
    
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_V), dtype=tl.float32)
    
    # Load rsqrt_var for these rows if RMSNorm is enabled
    if HAS_RMSNORM:
        rsqrt_var = tl.load(Rsqrt_Var_ptr + offs_n, mask=mask_n, other=1.0)
        
    for d_offset in range(0, D, BLOCK_SIZE_D):
        offs_d = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offs_d < D
        
        x_ptrs = X_ptr + offs_n[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
        x_tile = tl.load(x_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        
        if HAS_RMSNORM:
            w_norm = tl.load(W_Norm_ptr + offs_d, mask=mask_d, other=0.0)
            x_tile = x_tile * rsqrt_var[:, None] * w_norm[None, :]
            
        # Weight coordinates before packing are of shape (V, D).
        # We index elements flat as: idx = v * D + d
        flat_idx = offs_v[:, None] * D + offs_d[None, :]
        # Multiply-shift replaces GPU integer division (flat_idx // 5).
        # Same derivation as packed_ternary_gemm_kernel above.
        flat_idx_i64 = flat_idx.to(tl.int64)
        byte_idx = (flat_idx_i64 * 3435973837) >> 34
        trit_idx = (flat_idx_i64 - byte_idx * 5).to(tl.int32)
        
        w_packed = tl.load(Packed_W_ptr + byte_idx, mask=mask_v[:, None] & mask_d[None, :], other=0)
        w_packed_int = w_packed.to(tl.int64)
        
        is_0 = (trit_idx == 0)
        is_1 = (trit_idx == 1)
        is_2 = (trit_idx == 2)
        is_3 = (trit_idx == 3)
        
        power = tl.where(is_0, 1, 
                tl.where(is_1, 3, 
                tl.where(is_2, 9, 
                tl.where(is_3, 27, 81))))
        
        w_trit = (w_packed_int // power) % 3
        w_val = (w_trit - 1).to(tl.float32) * gamma
        
        accumulator += tl.dot(x_tile.to(tl.float32), tl.trans(w_val))
        
    if Bias_ptr is not None:
        bias = tl.load(Bias_ptr + offs_v, mask=mask_v, other=0.0)
        accumulator += bias[None, :]
        
    out_ptrs = Out_ptr + offs_n[:, None] * stride_out_n + offs_v[None, :] * stride_out_v
    tl.store(out_ptrs, accumulator, mask=mask_n[:, None] & mask_v[None, :])


class FusedPackedTernaryLinearTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor, num_elements: int, shape: tuple, gamma: float, 
                bias: torch.Tensor = None, norm_weight: torch.Tensor = None, eps: float = 1e-6) -> torch.Tensor:
        x = x.contiguous()
        w_packed = w_packed.contiguous()
        
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1])
        N, D = x_2d.shape
        V = shape[0]
        
        out = torch.empty((N, V), dtype=x.dtype, device=x.device)
        
        BLOCK_SIZE_N = 64
        BLOCK_SIZE_V = 128
        BLOCK_SIZE_D = 64
        
        has_rmsnorm = norm_weight is not None
        
        if has_rmsnorm:
            rsqrt_var = torch.empty(N, dtype=torch.float32, device=x.device)
            rmsnorm_rsqrt_var_kernel[(N,)](
                x_2d, rsqrt_var,
                x_2d.stride(0), x_2d.stride(1),
                N, D, eps,
                BLOCK_SIZE_D=64
            )
            w_norm_ptr = norm_weight
        else:
            rsqrt_var = None
            w_norm_ptr = None
            
        grid = (triton.cdiv(N, BLOCK_SIZE_N), triton.cdiv(V, BLOCK_SIZE_V))
        gamma_tensor = torch.tensor(gamma, dtype=torch.float32, device=x.device)
        
        fused_rmsnorm_ternary_gemm_kernel[grid](
            x_2d, w_packed, out, gamma_tensor, bias, rsqrt_var, w_norm_ptr,
            x_2d.stride(0), x_2d.stride(1),
            out.stride(0), out.stride(1),
            N, V, D,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_V=BLOCK_SIZE_V,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
            HAS_RMSNORM=has_rmsnorm
        )
        
        ctx.save_for_backward(x_2d, w_packed, torch.tensor(num_elements), torch.tensor(shape), gamma_tensor, bias, norm_weight, rsqrt_var, torch.tensor(eps))
        ctx.orig_shape = orig_shape
        ctx.has_rmsnorm = has_rmsnorm
        
        return out.view(orig_shape[:-1] + (V,))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None, None, None, None]:
        x_2d, w_packed, num_elements, shape_tensor, gamma_tensor, bias, norm_weight, rsqrt_var, eps_tensor = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        has_rmsnorm = ctx.has_rmsnorm
        shape = tuple(shape_tensor.tolist())
        numel = num_elements.item()
        eps = eps_tensor.item()
        
        from neuro_symbolic.quantization import unpack_ternary
        unpacked = unpack_ternary(w_packed, numel)
        w_effective = (unpacked * gamma_tensor).view(shape).to(dtype=grad_output.dtype)
        
        grad_output_2d = grad_output.contiguous().view(-1, shape[0])
        grad_x_norm_2d = grad_output_2d @ w_effective
        
        grad_bias = grad_output_2d.sum(dim=0) if bias is not None else None
        
        if has_rmsnorm:
            x_hat = x_2d * rsqrt_var[:, None]
            grad_w_norm = (grad_x_norm_2d * x_hat).sum(dim=0)
            dy_w = grad_x_norm_2d * norm_weight[None, :]
            mean_dy_w_x_hat = (dy_w * x_hat).mean(dim=-1, keepdim=True)
            grad_x_2d = rsqrt_var[:, None] * (dy_w - mean_dy_w_x_hat * x_hat)
            grad_x = grad_x_2d.view(orig_shape)
        else:
            grad_x = grad_x_norm_2d.view(orig_shape)
            grad_w_norm = None
            
        return grad_x, None, None, None, None, grad_bias, grad_w_norm, None


@triton.jit
def packed_2bit_gemm_kernel(
    X_ptr, Packed_W_ptr, Out_ptr, Gamma_ptr, Bias_ptr,
    stride_x_n, stride_x_d,
    stride_out_n, stride_out_v,
    N, V, D,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_v = tl.program_id(1)
    
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N
    
    offs_v = pid_v * BLOCK_SIZE_V + tl.arange(0, BLOCK_SIZE_V)
    mask_v = offs_v < V
    
    gamma = tl.load(Gamma_ptr)
    
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_V), dtype=tl.float32)
    
    for d_offset in range(0, D, BLOCK_SIZE_D):
        offs_d = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offs_d < D
        
        x_ptrs = X_ptr + offs_n[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
        x_tile = tl.load(x_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        
        # 2-bit packing flat index
        flat_idx = offs_v[:, None] * D + offs_d[None, :]
        byte_idx = flat_idx >> 2
        sub_idx = flat_idx & 3
        
        w_packed = tl.load(Packed_W_ptr + byte_idx, mask=mask_v[:, None] & mask_d[None, :], other=0)
        w_packed_int = w_packed.to(tl.int64)
        
        shift_amount = sub_idx * 2
        w_2bit = (w_packed_int >> shift_amount) & 3
        w_val = (w_2bit - 1).to(tl.float32) * gamma
        
        accumulator += tl.dot(x_tile.to(tl.float32), tl.trans(w_val))
        
    if Bias_ptr is not None:
        bias = tl.load(Bias_ptr + offs_v, mask=mask_v, other=0.0)
        accumulator += bias[None, :]
        
    out_ptrs = Out_ptr + offs_n[:, None] * stride_out_n + offs_v[None, :] * stride_out_v
    tl.store(out_ptrs, accumulator, mask=mask_n[:, None] & mask_v[None, :])


@triton.jit
def rmsnorm_rsqrt_var_kernel(
    X_ptr, Rsqrt_Var_ptr,
    stride_x_n, stride_x_d,
    N, D, eps,
    BLOCK_SIZE_D: tl.constexpr
):
    row_idx = tl.program_id(0)
    if row_idx >= N:
        return
        
    x_row_ptr = X_ptr + row_idx * stride_x_n
    
    sum_sq = 0.0
    for d_offset in range(0, D, BLOCK_SIZE_D):
        cols = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask = cols < D
        x = tl.load(x_row_ptr + cols * stride_x_d, mask=mask, other=0.0)
        sum_sq += tl.sum(x * x, axis=0)
        
    var = sum_sq / D
    rsqrt_var = tl.rsqrt(var + eps)
    tl.store(Rsqrt_Var_ptr + row_idx, rsqrt_var)


@triton.jit
def fused_rmsnorm_2bit_gemm_kernel(
    X_ptr, Packed_W_ptr, Out_ptr, Gamma_ptr, Bias_ptr, Rsqrt_Var_ptr, W_Norm_ptr,
    stride_x_n, stride_x_d,
    stride_out_n, stride_out_v,
    N, V, D,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_V: tl.constexpr,
    BLOCK_SIZE_D: tl.constexpr,
    HAS_RMSNORM: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_v = tl.program_id(1)
    
    offs_n = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    mask_n = offs_n < N
    
    offs_v = pid_v * BLOCK_SIZE_V + tl.arange(0, BLOCK_SIZE_V)
    mask_v = offs_v < V
    
    gamma = tl.load(Gamma_ptr)
    
    accumulator = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_V), dtype=tl.float32)
    
    # Load rsqrt_var for these rows if RMSNorm is enabled
    if HAS_RMSNORM:
        rsqrt_var = tl.load(Rsqrt_Var_ptr + offs_n, mask=mask_n, other=1.0)
        
    for d_offset in range(0, D, BLOCK_SIZE_D):
        offs_d = d_offset + tl.arange(0, BLOCK_SIZE_D)
        mask_d = offs_d < D
        
        x_ptrs = X_ptr + offs_n[:, None] * stride_x_n + offs_d[None, :] * stride_x_d
        x_tile = tl.load(x_ptrs, mask=mask_n[:, None] & mask_d[None, :], other=0.0)
        
        if HAS_RMSNORM:
            w_norm = tl.load(W_Norm_ptr + offs_d, mask=mask_d, other=0.0)
            x_tile = x_tile * rsqrt_var[:, None] * w_norm[None, :]
            
        # 2-bit packing flat index
        flat_idx = offs_v[:, None] * D + offs_d[None, :]
        byte_idx = flat_idx >> 2
        sub_idx = flat_idx & 3
        
        w_packed = tl.load(Packed_W_ptr + byte_idx, mask=mask_v[:, None] & mask_d[None, :], other=0)
        w_packed_int = w_packed.to(tl.int64)
        
        shift_amount = sub_idx * 2
        w_2bit = (w_packed_int >> shift_amount) & 3
        w_val = (w_2bit - 1).to(tl.float32) * gamma
        
        accumulator += tl.dot(x_tile.to(tl.float32), tl.trans(w_val))
        
    if Bias_ptr is not None:
        bias = tl.load(Bias_ptr + offs_v, mask=mask_v, other=0.0)
        accumulator += bias[None, :]
        
    out_ptrs = Out_ptr + offs_n[:, None] * stride_out_n + offs_v[None, :] * stride_out_v
    tl.store(out_ptrs, accumulator, mask=mask_n[:, None] & mask_v[None, :])


class FusedPacked2BitLinearTriton(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_packed: torch.Tensor, num_elements: int, shape: tuple, gamma: float, 
                bias: torch.Tensor = None, norm_weight: torch.Tensor = None, eps: float = 1e-6) -> torch.Tensor:
        x = x.contiguous()
        w_packed = w_packed.contiguous()
        
        orig_shape = x.shape
        x_2d = x.view(-1, orig_shape[-1])
        N, D = x_2d.shape
        V = shape[0]
        
        out = torch.empty((N, V), dtype=x.dtype, device=x.device)
        
        BLOCK_SIZE_N = 64
        BLOCK_SIZE_V = 128
        BLOCK_SIZE_D = 64
        
        has_rmsnorm = norm_weight is not None
        
        if has_rmsnorm:
            rsqrt_var = torch.empty(N, dtype=torch.float32, device=x.device)
            rmsnorm_rsqrt_var_kernel[(N,)](
                x_2d, rsqrt_var,
                x_2d.stride(0), x_2d.stride(1),
                N, D, eps,
                BLOCK_SIZE_D=64
            )
            w_norm_ptr = norm_weight
        else:
            rsqrt_var = None
            w_norm_ptr = None
            
        grid = (triton.cdiv(N, BLOCK_SIZE_N), triton.cdiv(V, BLOCK_SIZE_V))
        gamma_tensor = torch.tensor(gamma, dtype=torch.float32, device=x.device)
        
        fused_rmsnorm_2bit_gemm_kernel[grid](
            x_2d, w_packed, out, gamma_tensor, bias, rsqrt_var, w_norm_ptr,
            x_2d.stride(0), x_2d.stride(1),
            out.stride(0), out.stride(1),
            N, V, D,
            BLOCK_SIZE_N=BLOCK_SIZE_N,
            BLOCK_SIZE_V=BLOCK_SIZE_V,
            BLOCK_SIZE_D=BLOCK_SIZE_D,
            HAS_RMSNORM=has_rmsnorm
        )
        
        ctx.save_for_backward(x_2d, w_packed, torch.tensor(num_elements), torch.tensor(shape), gamma_tensor, bias, norm_weight, rsqrt_var, torch.tensor(eps))
        ctx.orig_shape = orig_shape
        ctx.has_rmsnorm = has_rmsnorm
        
        return out.view(orig_shape[:-1] + (V,))

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor, None, None, None, None, None, None, None]:
        x_2d, w_packed, num_elements, shape_tensor, gamma_tensor, bias, norm_weight, rsqrt_var, eps_tensor = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        has_rmsnorm = ctx.has_rmsnorm
        shape = tuple(shape_tensor.tolist())
        numel = num_elements.item()
        eps = eps_tensor.item()
        
        from neuro_symbolic.quantization import unpack_2bit
        unpacked = unpack_2bit(w_packed, numel)
        w_effective = (unpacked * gamma_tensor).view(shape).to(dtype=grad_output.dtype)
        
        grad_output_2d = grad_output.contiguous().view(-1, shape[0])
        grad_x_norm_2d = grad_output_2d @ w_effective
        
        grad_bias = grad_output_2d.sum(dim=0) if bias is not None else None
        
        if has_rmsnorm:
            x_hat = x_2d * rsqrt_var[:, None]
            grad_w_norm = (grad_x_norm_2d * x_hat).sum(dim=0)
            dy_w = grad_x_norm_2d * norm_weight[None, :]
            mean_dy_w_x_hat = (dy_w * x_hat).mean(dim=-1, keepdim=True)
            grad_x_2d = rsqrt_var[:, None] * (dy_w - mean_dy_w_x_hat * x_hat)
            grad_x = grad_x_2d.view(orig_shape)
        else:
            grad_x = grad_x_norm_2d.view(orig_shape)
            grad_w_norm = None
            
        return grad_x, None, None, None, None, grad_bias, grad_w_norm, None
