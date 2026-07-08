import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import BitLinear, QWEN3_BITLINEAR_TARGETS, swap_linear_to_bitlinear
from tests.test_qwen_vram_smoke import TinyQwen


def _active_lcsb_indices(model):
    return [
        idx
        for idx, layer in enumerate(model.model.layers)
        if getattr(layer, "is_active", None) is True
    ]


def test_fresh_model_without_target_modules_uses_core_default_targets(monkeypatch):
    from examples import qwen_finetune as qf

    monkeypatch.setattr(
        qf.AutoModelForCausalLM,
        "from_pretrained",
        lambda *args, **kwargs: TinyQwen(hidden_size=8, layers=2),
    )

    model = qf.fresh_model(torch.device("cpu"))

    bitlinear_modules = [module for module in model.modules() if isinstance(module, BitLinear)]
    assert len(bitlinear_modules) == 2 * len(QWEN3_BITLINEAR_TARGETS)
    assert all(module.weight.requires_grad for module in bitlinear_modules)

    trainable_ids = {id(param) for param in model.parameters() if param.requires_grad}
    bitlinear_weight_ids = {id(module.weight) for module in bitlinear_modules}
    assert trainable_ids == bitlinear_weight_ids


def test_block_cycling_lcsb_offsets_active_wrapper_for_excluded_layers(monkeypatch):
    from examples import qwen_finetune as qf

    model = TinyQwen(hidden_size=8, layers=4)
    swapped = swap_linear_to_bitlinear(
        model,
        target_modules=("q_proj",),
        exclude_start_layers=1,
        exclude_end_layers=1,
    )
    assert swapped == 2
    qf.freeze_non_bitlinear(model)

    monkeypatch.setattr(qf, "register_block_cycling_hooks", lambda blocks, optimizer: [])

    optimizer, hooks, on_step_start = qf.block_cycling_lcsb_setup(model, exclude_start_layers=1)

    assert hooks == []
    assert optimizer.active_block_idx == 0
    assert _active_lcsb_indices(model) == [1]

    on_step_start(0)
    assert optimizer.active_block_idx == 0
    assert _active_lcsb_indices(model) == [1]

    on_step_start(qf.ROTATE_EVERY_N_STEPS)
    assert optimizer.active_block_idx == 1
    assert _active_lcsb_indices(model) == [2]


@pytest.mark.parametrize("setup_name", ["block_cycling_setup", "block_cycling_lcsb_setup"])
def test_block_cycling_setups_reject_empty_bitlinear_blocks(setup_name):
    from examples import qwen_finetune as qf

    model = TinyQwen(hidden_size=8, layers=2)

    with pytest.raises(ValueError, match="No BitLinear layer blocks"):
        getattr(qf, setup_name)(model)
