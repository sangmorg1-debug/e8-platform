import torch
import pytest
from neuro_symbolic import pack_ternary, unpack_ternary, pack_2bit, unpack_2bit
from neuro_symbolic.kernels import FusedPackedTernaryLinear, FusedPacked2BitLinear

def test_packed_ternary_linear_correctness():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    in_features = 64
    out_features = 32
    batch_size = 4
    
    # Generate mock inputs
    x = torch.randn(batch_size, in_features, device=device)
    
    # Create ternary weights {-1, 0, 1}
    w_ternary = torch.randint(-1, 2, (out_features, in_features), dtype=torch.float32, device=device)
    gamma = 0.5
    bias = torch.randn(out_features, device=device)
    
    # Compute baseline linear output using PyTorch F.linear
    w_baseline = w_ternary * gamma
    baseline_out = torch.nn.functional.linear(x, w_baseline, bias)
    
    # Pack weights
    packed = pack_ternary(w_ternary)
    
    # Create FusedPackedTernaryLinear
    layer = FusedPackedTernaryLinear(in_features, out_features, bias=True, apply_rmsnorm=False).to(device)
    layer.load_packed_weights(packed, gamma)
    layer.bias.data.copy_(bias)
    
    # Run forward pass
    out_packed = layer(x)
    
    # Assert correctness
    assert torch.allclose(out_packed, baseline_out, atol=1e-5), "Packed GEMM output doesn't match baseline."
    
    # Test gradient backward pass
    x.requires_grad = True
    out_packed = layer(x)
    loss = out_packed.sum()
    loss.backward()
    
    grad_x_packed = x.grad.clone()
    
    # Baseline gradient
    x.grad = None
    baseline_out = torch.nn.functional.linear(x, w_baseline, bias)
    loss_baseline = baseline_out.sum()
    loss_baseline.backward()
    
    grad_x_baseline = x.grad.clone()
    
    assert torch.allclose(grad_x_packed, grad_x_baseline, atol=1e-5), "Packed GEMM gradient wrt x doesn't match baseline."


def test_pack_unpack_2bit_roundtrip():
    # Test pack/unpack roundtrip
    w = torch.tensor([-1.0, 0.0, 1.0, 0.0, 1.0, -1.0, 1.0, 0.0])
    packed = pack_2bit(w)
    unpacked = unpack_2bit(packed, w.numel())
    assert torch.equal(w, unpacked)


def test_packed_2bit_linear_correctness():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    in_features = 64
    out_features = 32
    batch_size = 4
    
    # Generate mock inputs
    x = torch.randn(batch_size, in_features, device=device)
    
    # Create ternary weights {-1, 0, 1}
    w_ternary = torch.randint(-1, 2, (out_features, in_features), dtype=torch.float32, device=device)
    gamma = 0.5
    bias = torch.randn(out_features, device=device)
    
    # Compute baseline linear output using PyTorch F.linear
    w_baseline = w_ternary * gamma
    baseline_out = torch.nn.functional.linear(x, w_baseline, bias)
    
    # Pack weights using 2-bit
    packed = pack_2bit(w_ternary)
    
    # Create FusedPacked2BitLinear
    layer = FusedPacked2BitLinear(in_features, out_features, bias=True, apply_rmsnorm=False).to(device)
    layer.load_packed_weights(packed, gamma)
    layer.bias.data.copy_(bias)
    
    # Run forward pass
    out_packed = layer(x)
    
    # Assert correctness
    assert torch.allclose(out_packed, baseline_out, atol=1e-5), "2-Bit Packed GEMM output doesn't match baseline."
    
    # Test gradient backward pass
    x.requires_grad = True
    out_packed = layer(x)
    loss = out_packed.sum()
    loss.backward()
    
    grad_x_packed = x.grad.clone()
    
    # Baseline gradient
    x.grad = None
    baseline_out = torch.nn.functional.linear(x, w_baseline, bias)
    loss_baseline = baseline_out.sum()
    loss_baseline.backward()
    
    grad_x_baseline = x.grad.clone()
    
    assert torch.allclose(grad_x_packed, grad_x_baseline, atol=1e-5), "2-Bit Packed GEMM gradient wrt x doesn't match baseline."


def test_packed_2bit_linear_cuda_bfloat16_forward_matches_baseline():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")

    device = torch.device("cuda")
    in_features = 64
    out_features = 32
    batch_size = 4

    x = torch.randn(batch_size, in_features, device=device, dtype=torch.bfloat16)
    w_ternary = torch.randint(-1, 2, (out_features, in_features), dtype=torch.float32, device=device)
    gamma = 0.5
    bias = torch.randn(out_features, device=device, dtype=torch.bfloat16)
    baseline_out = torch.nn.functional.linear(x, (w_ternary * gamma).to(torch.bfloat16), bias)

    layer = FusedPacked2BitLinear(in_features, out_features, bias=True, apply_rmsnorm=False).to(
        device=device,
        dtype=torch.bfloat16,
    )
    layer.load_packed_weights(pack_2bit(w_ternary), gamma)
    layer.bias.data.copy_(bias)

    out_packed = layer(x)

    assert torch.allclose(out_packed.float(), baseline_out.float(), atol=2e-2, rtol=2e-2)


def test_fused_rmsnorm_2bit_linear():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    in_features = 64
    out_features = 32
    batch_size = 4
    eps = 1e-6
    
    # Generate mock inputs
    x = torch.randn(batch_size, in_features, device=device, requires_grad=True)
    
    # Create ternary weights {-1, 0, 1}
    w_ternary = torch.randint(-1, 2, (out_features, in_features), dtype=torch.float32, device=device)
    gamma = 0.5
    bias = torch.randn(out_features, device=device, requires_grad=True)
    
    # RMSNorm weight
    w_norm = torch.randn(in_features, device=device, requires_grad=True)
    
    # 1. Baseline forward & backward
    # Apply RMSNorm in PyTorch
    variance = x.pow(2).mean(-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + eps) * w_norm
    
    # Compute baseline linear output
    w_baseline = w_ternary * gamma
    baseline_out = torch.nn.functional.linear(x_norm, w_baseline, bias)
    
    loss_baseline = baseline_out.sum()
    loss_baseline.backward()
    
    grad_x_baseline = x.grad.clone()
    grad_bias_baseline = bias.grad.clone()
    grad_w_norm_baseline = w_norm.grad.clone()
    
    # Reset grads
    x.grad = None
    bias.grad = None
    w_norm.grad = None
    
    # 2. Fused Packed forward & backward
    packed = pack_2bit(w_ternary)
    
    layer = FusedPacked2BitLinear(in_features, out_features, bias=True, apply_rmsnorm=True).to(device)
    layer.load_packed_weights(packed, gamma)
    with torch.no_grad():
        layer.rms_norm.weight.copy_(w_norm)
        layer.rms_norm.eps = eps
        layer.bias.data.copy_(bias)
        
    out_packed = layer(x)
    
    # Assert forward correctness
    assert torch.allclose(out_packed, baseline_out, atol=1e-5), "Fused RMSNorm + 2-Bit GEMM output doesn't match baseline."
    
    # Run backward pass
    loss_packed = out_packed.sum()
    loss_packed.backward()
    
    grad_x_packed = x.grad.clone()
    grad_bias_packed = layer.bias.grad.clone()
    grad_w_norm_packed = layer.rms_norm.weight.grad.clone()
    
    # Assert backward correctness
    assert torch.allclose(grad_x_packed, grad_x_baseline, atol=1e-4), "Pre-norm input gradient doesn't match baseline."
    assert torch.allclose(grad_bias_packed, grad_bias_baseline, atol=1e-5), "Bias gradient doesn't match baseline."
    assert torch.allclose(grad_w_norm_packed, grad_w_norm_baseline, atol=1e-4), "RMSNorm weight gradient doesn't match baseline."


def test_fused_rmsnorm_ternary_linear():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    in_features = 64
    out_features = 32
    batch_size = 4
    eps = 1e-6
    
    # Generate mock inputs
    x = torch.randn(batch_size, in_features, device=device, requires_grad=True)
    
    # Create ternary weights {-1, 0, 1}
    w_ternary = torch.randint(-1, 2, (out_features, in_features), dtype=torch.float32, device=device)
    gamma = 0.5
    bias = torch.randn(out_features, device=device, requires_grad=True)
    
    # RMSNorm weight
    w_norm = torch.randn(in_features, device=device, requires_grad=True)
    
    # 1. Baseline forward & backward
    # Apply RMSNorm in PyTorch
    variance = x.pow(2).mean(-1, keepdim=True)
    x_norm = x * torch.rsqrt(variance + eps) * w_norm
    
    # Compute baseline linear output
    w_baseline = w_ternary * gamma
    baseline_out = torch.nn.functional.linear(x_norm, w_baseline, bias)
    
    loss_baseline = baseline_out.sum()
    loss_baseline.backward()
    
    grad_x_baseline = x.grad.clone()
    grad_bias_baseline = bias.grad.clone()
    grad_w_norm_baseline = w_norm.grad.clone()
    
    # Reset grads
    x.grad = None
    bias.grad = None
    w_norm.grad = None
    
    # 2. Fused Packed forward & backward
    packed = pack_ternary(w_ternary)
    
    layer = FusedPackedTernaryLinear(in_features, out_features, bias=True, apply_rmsnorm=True).to(device)
    layer.load_packed_weights(packed, gamma)
    with torch.no_grad():
        layer.rms_norm.weight.copy_(w_norm)
        layer.rms_norm.eps = eps
        layer.bias.data.copy_(bias)
        
    out_packed = layer(x)
    
    # Assert forward correctness
    assert torch.allclose(out_packed, baseline_out, atol=1e-5), "Fused RMSNorm + Ternary GEMM output doesn't match baseline."
    
    # Run backward pass
    loss_packed = out_packed.sum()
    loss_packed.backward()
    
    grad_x_packed = x.grad.clone()
    grad_bias_packed = layer.bias.grad.clone()
    grad_w_norm_packed = layer.rms_norm.weight.grad.clone()
    
    # Assert backward correctness
    assert torch.allclose(grad_x_packed, grad_x_baseline, atol=1e-4), "Pre-norm input gradient doesn't match baseline."
    assert torch.allclose(grad_bias_packed, grad_bias_baseline, atol=1e-5), "Bias gradient doesn't match baseline."
    assert torch.allclose(grad_w_norm_packed, grad_w_norm_baseline, atol=1e-4), "RMSNorm weight gradient doesn't match baseline."


