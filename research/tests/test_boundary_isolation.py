import sys
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BitLinear,
    LowRankAdapter,
    swap_linear_to_bitlinear,
    add_low_rank_adapters,
    save_adapter_state,
    load_adapter_state,
)
from tests.test_qwen_vram_smoke import TinyQwen


class MockBufferOnlyModule(nn.Module):
    """Mock module that behaves like FusedPacked2BitLinear (no parameters, only buffers)."""
    def __init__(self, in_features=8, out_features=8):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("w_packed", torch.zeros(16, dtype=torch.uint8))
        self.register_buffer("gamma", torch.tensor(1.0, dtype=torch.float32))


def test_boundary_isolation_layer_exclusion():
    # Model has 4 layers (0, 1, 2, 3)
    model = TinyQwen(hidden_size=8, layers=4)

    # Exclude layer 0 and layer 3
    swapped = swap_linear_to_bitlinear(
        model,
        exclude_start_layers=1,
        exclude_end_layers=1,
    )

    # Total targets per layer in TinyQwen: 4 (attention) + 3 (mlp) = 7
    assert swapped == 2 * 7  # 14 modules swapped (layers 1 and 2 only)

    # Verify layer 0 and 3 are completely untouched (full-precision nn.Linear)
    for layer_idx in [0, 3]:
        layer = model.model.layers[layer_idx]
        for name, module in layer.named_modules():
            if name and not "." in name:  # first-level children like self_attn, mlp
                for child in module.modules():
                    assert not isinstance(child, BitLinear), f"Layer {layer_idx} should not be swapped"

    # Verify layers 1 and 2 are swapped
    for layer_idx in [1, 2]:
        layer = model.model.layers[layer_idx]
        has_bitlinear = False
        for child in layer.modules():
            if isinstance(child, BitLinear):
                has_bitlinear = True
        assert has_bitlinear, f"Layer {layer_idx} should have BitLinear modules"


def test_boundary_isolation_adapter_exclusion():
    # Model has 4 layers (0, 1, 2, 3)
    model = TinyQwen(hidden_size=8, layers=4)

    # Swap intermediate layers
    swap_linear_to_bitlinear(model, exclude_start_layers=1, exclude_end_layers=1)

    # Add adapters with exclusions (exclude 0 and 3)
    wrapped = add_low_rank_adapters(
        model,
        exclude_start_layers=1,
        exclude_end_layers=1,
        rank=4,
    )
    assert wrapped == 2 * 7  # 14 adapters added

    # Verify adapters are only present on layers 1 and 2
    for layer_idx in [0, 3]:
        layer = model.model.layers[layer_idx]
        for child in layer.modules():
            assert not isinstance(child, LowRankAdapter)

    for layer_idx in [1, 2]:
        layer = model.model.layers[layer_idx]
        has_adapter = False
        for child in layer.modules():
            if isinstance(child, LowRankAdapter):
                has_adapter = True
        assert has_adapter


def test_boundary_isolation_all_layers_excluded_swaps_none():
    model = TinyQwen(hidden_size=8, layers=4)

    swapped = swap_linear_to_bitlinear(
        model,
        exclude_start_layers=2,
        exclude_end_layers=2,
    )

    assert swapped == 0
    assert not any(isinstance(module, BitLinear) for module in model.modules())


def test_boundary_isolation_all_layers_excluded_wraps_none():
    model = TinyQwen(hidden_size=8, layers=4)
    swap_linear_to_bitlinear(model)

    wrapped = add_low_rank_adapters(
        model,
        exclude_start_layers=2,
        exclude_end_layers=2,
        rank=4,
    )

    assert wrapped == 0
    assert not any(isinstance(module, LowRankAdapter) for module in model.modules())


def test_boundary_isolation_rejects_negative_exclusions():
    model = TinyQwen(hidden_size=8, layers=4)

    try:
        swap_linear_to_bitlinear(model, exclude_start_layers=-1)
    except ValueError as exc:
        assert "exclude_start_layers" in str(exc)
    else:
        raise AssertionError("negative exclude_start_layers should fail")

    try:
        add_low_rank_adapters(model, exclude_end_layers=-1)
    except ValueError as exc:
        assert "exclude_end_layers" in str(exc)
    else:
        raise AssertionError("negative exclude_end_layers should fail")


def test_low_rank_adapter_device_dtype_fallback():
    # Test wrapping a module with only buffers (no parameters)
    base = MockBufferOnlyModule()
    
    # Should not crash and should correctly read dtype/device from buffers
    adapter = LowRankAdapter(base, rank=2)
    assert adapter.lora_a.weight.dtype == torch.float32
    assert adapter.lora_a.weight.device == base.gamma.device


def test_adapter_save_reload_with_boundary_isolation():
    import tempfile
    from pathlib import Path
    
    model = TinyQwen(hidden_size=8, layers=4)
    swap_linear_to_bitlinear(model, exclude_start_layers=1, exclude_end_layers=1)
    add_low_rank_adapters(model, exclude_start_layers=1, exclude_end_layers=1, rank=4)
    
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_result = save_adapter_state(model, path)
        
        # Create fresh model with same exclusions and load
        fresh = TinyQwen(hidden_size=8, layers=4)
        swap_linear_to_bitlinear(fresh, exclude_start_layers=1, exclude_end_layers=1)
        add_low_rank_adapters(fresh, exclude_start_layers=1, exclude_end_layers=1, rank=4)
        
        load_result = load_adapter_state(fresh, path)
        
    assert save_result["adapter_count"] == 14
    assert load_result["adapter_count"] == 14


def test_build_bnb_skip_modules():
    from examples.qwen_baseline_compare import build_bnb_skip_modules
    
    # 28 layers, start 2 excluded, end 2 excluded
    skip = build_bnb_skip_modules(num_layers=28, exclude_start=2, exclude_end=2)
    assert skip == [
        "model.layers.0",
        "model.layers.1",
        "model.layers.27",
        "model.layers.26",
    ]

    # No exclusions
    assert build_bnb_skip_modules(num_layers=28, exclude_start=0, exclude_end=0) == []


def test_baseline_compare_parser_includes_exclusions():
    from examples.qwen_baseline_compare import build_parser
    parser = build_parser()
    
    args = parser.parse_args(["--exclude-start-layers", "2", "--exclude-end-layers", "4"])
    assert args.exclude_start_layers == 2
    assert args.exclude_end_layers == 4


