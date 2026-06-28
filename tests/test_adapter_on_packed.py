import torch
import torch.nn as nn

from neuro_symbolic import (
    BitLinear,
    FusedPacked2BitLinear,
    FusedPackedTernaryLinear,
    LowRankAdapter,
    add_low_rank_adapters,
    freeze_non_adapter_parameters,
    pack_bitlinear_modules,
)


class TinyPackedTarget(nn.Module):
    def __init__(self, *, bias: bool = True):
        super().__init__()
        self.q_proj = BitLinear(4, 3, bias=bias, apply_rmsnorm=False)
        self.other = BitLinear(4, 3, bias=bias, apply_rmsnorm=False)

    def forward(self, x):
        return self.q_proj(x)


def test_pack_bitlinear_modules_replaces_targets_and_preserves_lambda_one_output():
    torch.manual_seed(0)
    model = TinyPackedTarget(bias=True)
    model.q_proj.set_lambda(1.0)
    x = torch.randn(2, 4)
    with torch.no_grad():
        reference = model(x)

    packed = pack_bitlinear_modules(model, target_modules={"q_proj"}, bits=2)

    assert packed == 1
    assert isinstance(model.q_proj, FusedPacked2BitLinear)
    assert isinstance(model.other, BitLinear)
    with torch.no_grad():
        after = model(x)
    torch.testing.assert_close(after, reference, atol=1e-6, rtol=1e-6)


def test_pack_bitlinear_modules_supports_ternary_packing():
    model = TinyPackedTarget(bias=False)

    packed = pack_bitlinear_modules(model, target_modules={"q_proj"}, bits=1)

    assert packed == 1
    assert isinstance(model.q_proj, FusedPackedTernaryLinear)


def test_low_rank_adapter_wraps_packed_layer_with_zero_initial_delta():
    torch.manual_seed(0)
    model = TinyPackedTarget(bias=False)
    model.q_proj.set_lambda(1.0)
    pack_bitlinear_modules(model, target_modules={"q_proj"}, bits=2)
    x = torch.randn(2, 4)
    with torch.no_grad():
        reference = model(x)

    added = add_low_rank_adapters(model, target_modules={"q_proj"}, rank=2, alpha=4.0)
    trainable = freeze_non_adapter_parameters(model)

    assert added == 1
    assert trainable == 2
    assert isinstance(model.q_proj, LowRankAdapter)
    assert isinstance(model.q_proj.base, FusedPacked2BitLinear)
    with torch.no_grad():
        after = model(x)
    torch.testing.assert_close(after, reference, atol=1e-6, rtol=1e-6)


def test_packed_layer_backward_accepts_bfloat16_gradients():
    torch.manual_seed(0)
    model = TinyPackedTarget(bias=False).to(dtype=torch.bfloat16)
    model.q_proj.set_lambda(1.0)
    pack_bitlinear_modules(model, target_modules={"q_proj"}, bits=2)
    x = torch.randn(2, 4, dtype=torch.bfloat16, requires_grad=True)

    loss = model(x).float().sum()
    loss.backward()

    assert x.grad is not None
    assert x.grad.dtype == torch.bfloat16


def test_qwen_adapter_smoke_parser_accepts_adapter_on_packed_options():
    from examples.qwen_adapter_smoke import build_parser

    args = build_parser().parse_args(["--adapter-on-packed", "--packed-bits", "1"])

    assert args.adapter_on_packed is True
    assert args.packed_bits == 1
