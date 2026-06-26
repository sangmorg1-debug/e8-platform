from pathlib import Path

import torch
import torch.nn as nn
import math

from neuro_symbolic import BitLinear, QWEN3_BITLINEAR_TARGETS


class TinyAttention(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.k_proj(x) + self.v_proj(x))


class TinyMLP(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.down_proj(torch.nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class TinyLayer(nn.Module):
    def __init__(self, hidden_size):
        super().__init__()
        self.self_attn = TinyAttention(hidden_size)
        self.mlp = TinyMLP(hidden_size)
        self.keep_full_precision = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        return self.keep_full_precision(x + self.self_attn(x) + self.mlp(x))


class TinyBackbone(nn.Module):
    def __init__(self, hidden_size, layers):
        super().__init__()
        self.layers = nn.ModuleList([TinyLayer(hidden_size) for _ in range(layers)])

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


class TinyQwen(nn.Module):
    def __init__(self, hidden_size=8, layers=2):
        super().__init__()
        self.model = TinyBackbone(hidden_size, layers)

    def forward(self, x):
        return self.model(x)


def test_qwen_integration_delegates_surgery_to_core_api():
    source = Path("examples/qwen_integration.py").read_text()

    assert "def swap_to_bitlinear" not in source
    assert "def set_all_lambda" not in source
    assert "TARGET_LINEAR_NAMES =" not in source
    assert "swap_linear_to_bitlinear" in source
    assert "set_bitlinear_lambda" in source


def test_prepare_qwen_for_block_cycling_freezes_everything_except_bitlinear():
    from examples.qwen_vram_smoke import prepare_qwen_for_block_cycling

    model = TinyQwen(layers=3)

    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=False,
        lambda_value=0.25,
        lr=1e-3,
        inactive_lr=1e-5,
    )

    assert setup.swapped_modules == 3 * len(QWEN3_BITLINEAR_TARGETS)
    assert len(setup.blocks) == 3
    assert setup.optimizer.active_block_idx == 0
    assert setup.trainable_parameter_tensors == 3 * len(QWEN3_BITLINEAR_TARGETS)

    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    bitlinear_ids = {id(module.weight) for module in model.modules() if isinstance(module, BitLinear)}

    assert trainable_ids == bitlinear_ids
    assert all(module.lambda_t.item() == 0.25 for module in model.modules() if isinstance(module, BitLinear))
    assert not model.model.layers[0].keep_full_precision.weight.requires_grad


def test_build_text_batches_chunks_real_text_tokens():
    from examples.qwen_vram_smoke import build_text_batches

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [int(part) for part in text.split()]}

    batches = build_text_batches(
        FakeTokenizer(),
        ["1 2 3", "4 5 6 7"],
        seq_len=3,
        max_batches=2,
        device=torch.device("cpu"),
    )

    assert batches.tolist() == [[1, 2, 3], [4, 5, 6]]


def test_build_text_batches_rejects_too_little_text():
    from examples.qwen_vram_smoke import build_text_batches

    class FakeTokenizer:
        def __call__(self, text, add_special_tokens=False):
            return {"input_ids": [1, 2]}

    try:
        build_text_batches(FakeTokenizer(), ["tiny"], seq_len=4, max_batches=1, device=torch.device("cpu"))
    except ValueError as exc:
        assert "Not enough tokenized text" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_quality_gate_summary_reports_zero_shot_and_training_deltas():
    from examples.qwen_vram_smoke import quality_gate_summary

    summary = quality_gate_summary(reference_loss=2.0, zero_shot_loss=5.0, trained_loss=4.0)

    assert summary["zero_shot_loss_delta"] == 3.0
    assert summary["trained_loss_delta"] == 2.0
    assert summary["zero_shot_regressed_vs_reference"] is True
    assert summary["trained_beats_zero_shot"] is True
    assert summary["recovered_zero_shot_regression_fraction"] == 1 / 3


def test_parser_accepts_quality_smoke_mode():
    from examples.qwen_vram_smoke import build_parser

    args = build_parser().parse_args(["--mode", "quality-smoke", "--quality-text", "texts.txt"])

    assert args.mode == "quality-smoke"
    assert args.quality_text == "texts.txt"


def test_json_safe_report_replaces_non_finite_floats():
    from examples.qwen_vram_smoke import json_safe_report

    safe = json_safe_report({"loss": math.nan, "nested": [math.inf, -math.inf, 1.5]})

    assert safe == {"loss": None, "nested": [None, None, 1.5]}


def test_select_cyclic_batch_uses_all_training_rows_with_wraparound():
    from examples.qwen_vram_smoke import select_cyclic_batch

    batches = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7]])

    first, first_indices = select_cyclic_batch(batches, step=0, batch_size=2)
    second, second_indices = select_cyclic_batch(batches, step=1, batch_size=2)
    wrapped, wrapped_indices = select_cyclic_batch(batches, step=1, batch_size=3)

    assert first.tolist() == [[0, 1], [2, 3]]
    assert first_indices == [0, 1]
    assert second.tolist() == [[4, 5], [6, 7]]
    assert second_indices == [2, 3]
    assert wrapped.tolist() == [[6, 7], [0, 1], [2, 3]]
    assert wrapped_indices == [3, 0, 1]
