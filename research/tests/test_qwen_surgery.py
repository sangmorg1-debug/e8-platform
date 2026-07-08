import json

import pytest
import torch
import torch.nn as nn

from neuro_symbolic import (
    BitLinear,
    LowRankAdapter,
    QWEN3_BITLINEAR_TARGETS,
    add_low_rank_adapters,
    collect_bitlinear_layer_blocks,
    collect_low_rank_adapter_parameters,
    freeze_non_adapter_parameters,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)


class TinyQwenAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.LayerNorm(hidden_size)
        self.k_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        q = self.q_norm(self.q_proj(x))
        k = self.k_norm(self.k_proj(x))
        v = self.v_proj(x)
        return self.o_proj(q + k + v)


class TinyQwenMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))


class TinyQwenDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = TinyQwenAttention(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = TinyQwenMLP(hidden_size)
        self.extra_projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        attn = self.self_attn(self.input_layernorm(x))
        x = x + attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x + self.extra_projection(x)


class TinyQwenBackbone(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int, vocab_size: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([TinyQwenDecoderLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyQwenForCausalLM(nn.Module):
    def __init__(self, hidden_size: int = 8, num_layers: int = 2, vocab_size: int = 16):
        super().__init__()
        self.model = TinyQwenBackbone(hidden_size, num_layers, vocab_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids):
        return self.lm_head(self.model(input_ids))


def test_swap_linear_to_bitlinear_preserves_qwen_lambda_zero_equivalence():
    torch.manual_seed(0)
    model = TinyQwenForCausalLM()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        reference = model(input_ids)

    swapped = swap_linear_to_bitlinear(model, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 0.0)

    assert swapped == 2 * len(QWEN3_BITLINEAR_TARGETS)
    assert all(not module.apply_rmsnorm for module in model.modules() if isinstance(module, BitLinear))
    assert isinstance(model.model.layers[0].self_attn.q_proj, BitLinear)
    assert isinstance(model.model.layers[0].mlp.down_proj, BitLinear)
    assert isinstance(model.model.layers[0].extra_projection, nn.Linear)
    assert isinstance(model.model.embed_tokens, nn.Embedding)
    assert isinstance(model.lm_head, nn.Linear)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    with torch.no_grad():
        after_swap = model(input_ids)
    assert torch.allclose(reference, after_swap, atol=1e-5)


def test_swap_linear_to_bitlinear_is_idempotent_and_keeps_dtype():
    model = TinyQwenForCausalLM().to(dtype=torch.float64)

    first = swap_linear_to_bitlinear(model, apply_rmsnorm=False)
    second = swap_linear_to_bitlinear(model, apply_rmsnorm=False)

    assert first == 2 * len(QWEN3_BITLINEAR_TARGETS)
    assert second == 0
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float64


def test_collect_bitlinear_layer_blocks_returns_one_block_per_decoder_layer():
    model = TinyQwenForCausalLM(num_layers=3)
    swap_linear_to_bitlinear(model, apply_rmsnorm=False)

    blocks = collect_bitlinear_layer_blocks(model)

    assert len(blocks) == 3
    assert all(len(block) == len(QWEN3_BITLINEAR_TARGETS) for block in blocks)
    block_param_ids = {id(param) for block in blocks for param in block}
    bitlinear_weight_ids = {id(module.weight) for module in model.modules() if isinstance(module, BitLinear)}
    assert block_param_ids == bitlinear_weight_ids


def test_add_low_rank_adapters_wraps_bitlinear_targets_and_preserves_zero_delta_initially():
    torch.manual_seed(0)
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "o_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        reference = model(input_ids)

    added = add_low_rank_adapters(model, target_modules={"q_proj", "o_proj"}, rank=2, alpha=4.0)

    assert added == 2
    assert isinstance(model.model.layers[0].self_attn.q_proj, LowRankAdapter)
    assert isinstance(model.model.layers[0].self_attn.q_proj.base, BitLinear)
    assert isinstance(model.model.layers[0].self_attn.o_proj, LowRankAdapter)
    with torch.no_grad():
        after = model(input_ids)
    assert torch.allclose(reference, after, atol=1e-6)


def test_freeze_non_adapter_parameters_leaves_only_low_rank_weights_trainable():
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, target_modules={"q_proj"}, apply_rmsnorm=False)
    add_low_rank_adapters(model, target_modules={"q_proj"}, rank=2, alpha=4.0)

    trainable = freeze_non_adapter_parameters(model)
    adapter_params = collect_low_rank_adapter_parameters(model)

    assert trainable == len(adapter_params)
    assert adapter_params
    assert all(param.requires_grad for param in adapter_params)
    assert all(
        param.requires_grad == any(param is adapter_param for adapter_param in adapter_params)
        for param in model.parameters()
    )


def test_swap_linear_to_bitlinear_with_rmsnorm():
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, apply_rmsnorm=True)
    bitlinears = [m for m in model.modules() if isinstance(m, BitLinear)]
    assert len(bitlinears) > 0
    assert all(m.apply_rmsnorm for m in bitlinears)


def test_add_low_rank_adapters_with_dora():
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, target_modules={"q_proj"}, apply_rmsnorm=False)
    add_low_rank_adapters(model, target_modules={"q_proj"}, rank=2, alpha=4.0, use_dora=True)
    adapters = [m for m in model.modules() if isinstance(m, LowRankAdapter)]
    assert len(adapters) == 1
    assert adapters[0].use_dora is True
    assert adapters[0].dora_m is not None


def test_bitlinear_dsq_preserves_lambda_zero_equivalence():
    torch.manual_seed(0)
    plain = BitLinear(4, 3, bias=True, apply_rmsnorm=False, use_dsq=False)
    dsq = BitLinear(4, 3, bias=True, apply_rmsnorm=False, use_dsq=True, dsq_alpha=0.35)
    with torch.no_grad():
        dsq.weight.copy_(plain.weight)
        dsq.bias.copy_(plain.bias)
        plain.lambda_t.fill_(0.0)
        dsq.lambda_t.fill_(0.0)

    noncontiguous = torch.randn(2, 4, 5).transpose(1, 2)
    for x in (torch.randn(5, 4), torch.randn(2, 5, 4), noncontiguous):
        torch.testing.assert_close(dsq(x), plain(x), atol=1e-6, rtol=1e-6)


def test_swap_linear_to_bitlinear_applies_dsq_only_to_down_proj():
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)

    swapped = swap_linear_to_bitlinear(
        model,
        target_modules={"q_proj", "up_proj", "down_proj"},
        apply_rmsnorm=False,
        use_dsq=True,
    )

    assert swapped == 3
    assert model.model.layers[0].self_attn.q_proj.use_dsq is False
    assert model.model.layers[0].mlp.up_proj.use_dsq is False
    assert model.model.layers[0].mlp.down_proj.use_dsq is True


def test_apply_dac_corrections(tmp_path):
    from neuro_symbolic import apply_dac_corrections, DACCorrectedRMSNorm
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=2)
    
    # Create a dummy calibration report
    report = {
        "format": "dac_activation_shift_v1",
        "layers": {
            "0": [0.1] * 8,
            "1": [-0.2] * 8
        }
    }
    report_file = tmp_path / "report.json"
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(report, f)
        
    applied = apply_dac_corrections(model, report_file)
    assert applied == 2
    assert isinstance(model.model.layers[0].post_attention_layernorm, DACCorrectedRMSNorm)
    assert isinstance(model.model.layers[1].post_attention_layernorm, DACCorrectedRMSNorm)
    
    torch.testing.assert_close(
        model.model.layers[0].post_attention_layernorm.bias_correction,
        torch.tensor([0.1] * 8)
    )
    torch.testing.assert_close(
        model.model.layers[1].post_attention_layernorm.bias_correction,
        torch.tensor([-0.2] * 8)
    )


def test_dac_corrected_rmsnorm_supports_signed_scale():
    from neuro_symbolic import DACCorrectedRMSNorm

    class PassThroughNorm(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(3))

        def forward(self, x):
            return x

    wrapped = DACCorrectedRMSNorm(PassThroughNorm(), correction_scale=0.25)
    with torch.no_grad():
        wrapped.bias_correction.copy_(torch.tensor([1.0, 2.0, 3.0]))

    x = torch.tensor([[10.0, 10.0, 10.0]])
    torch.testing.assert_close(wrapped(x), torch.tensor([[9.75, 9.5, 9.25]]))

    wrapped.correction_scale = -0.25
    torch.testing.assert_close(wrapped(x), torch.tensor([[10.25, 10.5, 10.75]]))


def test_apply_dac_corrections_reapplies_scale_without_double_wrapping(tmp_path):
    from neuro_symbolic import apply_dac_corrections, DACCorrectedRMSNorm

    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    report_file = tmp_path / "report.json"
    report_file.write_text(
        json.dumps({"format": "dac_activation_shift_v1", "layers": {"0": [0.1] * 8}}),
        encoding="utf-8",
    )

    assert apply_dac_corrections(model, report_file, correction_scale=0.25) == 1
    wrapped = model.model.layers[0].post_attention_layernorm
    assert isinstance(wrapped, DACCorrectedRMSNorm)
    assert wrapped.correction_scale == 0.25

    assert apply_dac_corrections(model, report_file, correction_scale=-0.1) == 1
    assert model.model.layers[0].post_attention_layernorm is wrapped
    assert wrapped.correction_scale == -0.1


def test_apply_dac_corrections_rejects_bad_format(tmp_path):
    from neuro_symbolic import apply_dac_corrections

    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    report_file = tmp_path / "bad.json"
    report_file.write_text(json.dumps({"format": "wrong", "layers": {}}), encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid shift report format"):
        apply_dac_corrections(model, report_file)


def test_apply_dac_corrections_rejects_shape_mismatch_without_wrapping(tmp_path):
    from neuro_symbolic import apply_dac_corrections, DACCorrectedRMSNorm

    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    original_norm = model.model.layers[0].post_attention_layernorm
    report_file = tmp_path / "bad_shape.json"
    report_file.write_text(
        json.dumps({"format": "dac_activation_shift_v1", "layers": {"0": [0.1] * 7}}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="DAC shift shape mismatch"):
        apply_dac_corrections(model, report_file)

    assert model.model.layers[0].post_attention_layernorm is original_norm
    assert not isinstance(model.model.layers[0].post_attention_layernorm, DACCorrectedRMSNorm)
