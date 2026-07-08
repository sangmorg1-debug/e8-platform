import torch
import torch.nn as nn
from neuro_symbolic.quantization import RMSNorm, BitLinear, pack_ternary, unpack_ternary

def test_rms_norm():
    dim = 64
    norm = RMSNorm(dim)
    x = torch.randn(10, dim) * 5.0
    out = norm(x)
    # Output RMS should be close to 1.0 (excluding the learnable scale weight which defaults to 1.0)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)

def test_bit_linear_quantization():
    torch.manual_seed(42)
    in_features, out_features = 32, 16
    layer = BitLinear(in_features, out_features, bias=False)
    
    # Verify weights quantize to {-1, 0, 1} * scale (gamma)
    w_quant, gamma = layer.quantize_weights()
    unique_vals = torch.unique(w_quant)
    for val in unique_vals.tolist():
        assert val in [-1.0, 0.0, 1.0]
        
    assert gamma > 0.0

def test_bit_linear_forward_backward():
    torch.manual_seed(42)
    in_features, out_features = 32, 16
    layer = BitLinear(in_features, out_features, bias=True)
    
    # Blend fully continuous vs fully quantized
    x = torch.randn(4, in_features)
    
    # 1. Lambda = 0 (continuous weight training)
    layer.set_lambda(0.0)
    out_cont = layer(x)
    
    # 2. Lambda = 1 (quantized weight training)
    layer.set_lambda(1.0)
    out_quant = layer(x)
    
    # Since weights are randomized, continuous and quantized outputs should differ
    assert not torch.allclose(out_cont, out_quant)
    
    # Check backward pass does not yield NaN/Inf and propagates to latent weights
    loss = out_quant.sum()
    loss.backward()
    
    assert layer.weight.grad is not None
    assert not torch.isnan(layer.weight.grad).any()
    assert not torch.isinf(layer.weight.grad).any()
    if layer.bias is not None:
        assert layer.bias.grad is not None

def test_pack_unpack_ternary_round_trip():
    torch.manual_seed(0)
    for n in [1, 4, 5, 6, 17, 1000]:
        w_quant = torch.randint(-1, 2, (n,)).float()
        packed = pack_ternary(w_quant)
        assert packed.dtype == torch.uint8
        assert packed.numel() == -(-n // 5)  # ceil(n/5)
        unpacked = unpack_ternary(packed, n)
        assert torch.equal(unpacked, w_quant)

def test_bit_linear_frozen_inference_matches_quantized_forward():
    """The actual point of compression: reconstructing a model purely from
    packed bytes + scale must produce IDENTICAL output to the live
    quantize_weights() forward path, not just a plausible approximation."""
    torch.manual_seed(0)
    layer = BitLinear(32, 16, bias=False, scaling_mode="median")
    layer.set_lambda(1.0)
    x = torch.randn(4, 32)

    live_out = layer(x)

    w_quant, gamma = layer.quantize_weights()
    packed = pack_ternary(w_quant)
    unpacked = unpack_ternary(packed, w_quant.numel())
    assert torch.equal(unpacked, w_quant.flatten())

    effective_weight = (unpacked * gamma).view(layer.weight.shape)
    layer.load_frozen_weight(effective_weight)
    frozen_out = layer(x)

    assert torch.equal(live_out, frozen_out)

def test_bit_linear_median_scaling_mode():
    """BitNet b1.58 Reloaded (small-model stability finding) recommends
    median-based gamma scaling over mean-based for small from-scratch
    networks. quantize_weights() must support both, defaulting to 'mean'
    to preserve existing behavior."""
    torch.manual_seed(0)
    layer = BitLinear(16, 8, bias=False, scaling_mode="median")
    w_quant, gamma = layer.quantize_weights()
    assert torch.isclose(gamma, layer.weight.abs().median())
    unique_vals = torch.unique(w_quant)
    for val in unique_vals.tolist():
        assert val in [-1.0, 0.0, 1.0]

    default_layer = BitLinear(16, 8, bias=False)
    assert default_layer.scaling_mode == "mean"


def test_bit_linear_row_mean_scaling_mode_returns_per_output_scale():
    layer = BitLinear(3, 2, bias=False, scaling_mode="row-mean")
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 3.0, 5.0], [-2.0, 0.0, 4.0]]))

    w_quant, gamma = layer.quantize_weights()

    assert gamma.shape == (2, 1)
    assert torch.allclose(gamma, torch.tensor([[3.0], [2.0]]))
    assert torch.equal(w_quant, torch.tensor([[0.0, 1.0, 1.0], [-1.0, 0.0, 1.0]]))


def test_bit_linear_row_median_scaling_mode_returns_per_output_scale():
    layer = BitLinear(3, 2, bias=False, scaling_mode="row-median")
    with torch.no_grad():
        layer.weight.copy_(torch.tensor([[1.0, 3.0, 5.0], [-2.0, 0.0, 4.0]]))

    _, gamma = layer.quantize_weights()

    assert gamma.shape == (2, 1)
    assert torch.allclose(gamma, torch.tensor([[3.0], [2.0]]))


def test_bit_linear_apply_rmsnorm_false_matches_plain_linear_at_lambda_zero():
    """A BitLinear grafted onto an already-pretrained model (e.g. Qwen3, which
    has its own RMSNorm/q_norm/k_norm around these projections) must reproduce
    the original nn.Linear exactly at lambda_t=0 - not silently rescale the
    input through an extra RMSNorm the original model never had."""
    torch.manual_seed(0)
    in_features, out_features = 32, 16
    x = torch.randn(4, in_features) * 0.2  # deliberately not unit-RMS, like real activations

    ref_linear = nn.Linear(in_features, out_features, bias=False)

    layer = BitLinear(in_features, out_features, bias=False, apply_rmsnorm=False)
    with torch.no_grad():
        layer.weight.copy_(ref_linear.weight)
    layer.set_lambda(0.0)

    ref_out = ref_linear(x)
    bit_out = layer(x)
    assert torch.allclose(ref_out, bit_out, atol=1e-5)

def test_bit_linear_checkpoint_matches_non_checkpoint():
    torch.manual_seed(42)
    in_features, out_features = 32, 16

    layer_ref = BitLinear(in_features, out_features, bias=True, use_checkpoint=False)
    layer_ckpt = BitLinear(in_features, out_features, bias=True, use_checkpoint=True)
    layer_ckpt.load_state_dict(layer_ref.state_dict())

    x_ref = torch.randn(4, in_features, requires_grad=True)
    x_ckpt = x_ref.clone().detach().requires_grad_(True)

    out_ref = layer_ref(x_ref)
    out_ckpt = layer_ckpt(x_ckpt)
    assert torch.allclose(out_ref, out_ckpt, atol=1e-6)

    out_ref.sum().backward()
    out_ckpt.sum().backward()

    assert torch.allclose(x_ref.grad, x_ckpt.grad, atol=1e-6)
    assert torch.allclose(layer_ref.weight.grad, layer_ckpt.weight.grad, atol=1e-6)
    assert torch.allclose(layer_ref.bias.grad, layer_ckpt.bias.grad, atol=1e-6)
