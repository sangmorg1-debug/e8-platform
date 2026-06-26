from pathlib import Path

import torch
import torch.nn as nn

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
