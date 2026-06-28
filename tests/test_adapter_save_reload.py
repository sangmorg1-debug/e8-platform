"""Tests for adapter state persistence (save_adapter_state / load_adapter_state)."""
from __future__ import annotations

import tempfile
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from neuro_symbolic import (
    LowRankAdapter,
    add_low_rank_adapters,
    freeze_non_adapter_parameters,
    load_adapter_state,
    save_adapter_state,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)


# ---------------------------------------------------------------------------
# Tiny model fixtures
# ---------------------------------------------------------------------------

class _TinyAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.o_proj(self.q_proj(x) + self.v_proj(x))


class _TinyModel(nn.Module):
    def __init__(self, d: int = 8, layers: int = 2):
        super().__init__()
        self.embed = nn.Embedding(16, d)
        self.model = nn.ModuleDict(
            {"layers": nn.ModuleList([_TinyAttn(d) for _ in range(layers)])}
        )
        self.lm_head = nn.Linear(d, 16, bias=False)

    def forward(self, x):
        h = self.embed(x).float()
        for layer in self.model["layers"]:
            h = layer(h)
        return self.lm_head(h)



def _make_adapter_model(d: int = 8, layers: int = 2, rank: int = 2) -> nn.Module:
    model = _TinyModel(d=d, layers=layers)
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "v_proj", "o_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    add_low_rank_adapters(model, target_modules={"q_proj", "v_proj", "o_proj"}, rank=rank, alpha=float(rank * 2))
    freeze_non_adapter_parameters(model)
    # Randomize adapter weights so save/reload has something non-trivial to check
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowRankAdapter):
                nn.init.normal_(module.lora_a.weight)
                nn.init.normal_(module.lora_b.weight)
    return model


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_save_adapter_state_returns_summary():
    model = _make_adapter_model()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        result = save_adapter_state(model, path)
    assert result["adapter_count"] == 6  # 3 projections * 2 layers
    assert "path" in result


def test_save_creates_file():
    model = _make_adapter_model()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "sub" / "adapters.pt"
        save_adapter_state(model, path)
        assert path.exists()


def test_load_adapter_state_roundtrip_weight_equality():
    """Loaded weights must be identical to saved weights on CPU."""
    model = _make_adapter_model(rank=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model, path)

        # Build a fresh model with zeroed adapters
        fresh = _make_adapter_model(rank=2)
        with torch.no_grad():
            for mod in fresh.modules():
                if isinstance(mod, LowRankAdapter):
                    nn.init.zeros_(mod.lora_a.weight)
                    nn.init.zeros_(mod.lora_b.weight)

        load_adapter_state(fresh, path)

    orig_adapters = [m for m in model.modules() if isinstance(m, LowRankAdapter)]
    fresh_adapters = [m for m in fresh.modules() if isinstance(m, LowRankAdapter)]
    assert len(orig_adapters) == len(fresh_adapters)
    for orig, restored in zip(orig_adapters, fresh_adapters):
        assert torch.allclose(orig.lora_a.weight, restored.lora_a.weight, atol=1e-7), \
            "lora_a weights differ after reload"
        assert torch.allclose(orig.lora_b.weight, restored.lora_b.weight, atol=1e-7), \
            "lora_b weights differ after reload"


def test_load_adapter_state_output_equivalent():
    """Model output must be identical before and after save/reload roundtrip.

    We deepcopy the original model (to share base weights) and zero its
    adapter weights before loading.  This isolates the adapter state as the
    only variable.
    """
    import copy
    torch.manual_seed(42)
    model = _make_adapter_model(rank=2)
    x = torch.randint(0, 16, (1, 4))

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model, path)

        # Fresh copy with identical base weights but zeroed adapters
        fresh = copy.deepcopy(model)
        with torch.no_grad():
            for mod in fresh.modules():
                if isinstance(mod, LowRankAdapter):
                    nn.init.zeros_(mod.lora_a.weight)
                    nn.init.zeros_(mod.lora_b.weight)

        load_adapter_state(fresh, path)

    model.eval()
    fresh.eval()
    with torch.no_grad():
        out_orig = model(x)
        out_fresh = fresh(x)

    assert torch.allclose(out_orig, out_fresh, atol=1e-6), \
        f"Max abs diff after reload: {(out_orig - out_fresh).abs().max().item()}"



def test_load_adapter_state_rejects_wrong_format():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "bad.pt"
        torch.save({"format": "not_a_real_format", "adapters": []}, path)
        model = _make_adapter_model(rank=2)
        with pytest.raises(ValueError, match="Unrecognized adapter state format"):
            load_adapter_state(model, path)


def test_load_adapter_state_rejects_count_mismatch():
    model_a = _make_adapter_model(layers=2, rank=2)  # 6 adapters
    model_b = _make_adapter_model(layers=1, rank=2)  # 3 adapters
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model_a, path)
        with pytest.raises(ValueError, match="count mismatch"):
            load_adapter_state(model_b, path)


def test_load_adapter_state_rejects_rank_mismatch():
    model_r2 = _make_adapter_model(rank=2)
    model_r4 = _make_adapter_model(rank=4)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model_r2, path)
        with pytest.raises(ValueError, match="rank"):
            load_adapter_state(model_r4, path)


def test_load_adapter_state_rejects_name_mismatch_before_copying_weights():
    model = _make_adapter_model(rank=2)
    fresh = _make_adapter_model(rank=2)
    with torch.no_grad():
        for mod in fresh.modules():
            if isinstance(mod, LowRankAdapter):
                nn.init.zeros_(mod.lora_a.weight)
                nn.init.zeros_(mod.lora_b.weight)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["adapters"][0]["name"] = "wrong.adapter.name"
        torch.save(state, path)

        with pytest.raises(ValueError, match="name mismatch"):
            load_adapter_state(fresh, path)

    assert all(
        torch.count_nonzero(mod.lora_a.weight).item() == 0
        and torch.count_nonzero(mod.lora_b.weight).item() == 0
        for mod in fresh.modules()
        if isinstance(mod, LowRankAdapter)
    )


def test_load_adapter_state_rejects_shape_mismatch_before_partial_copy():
    model = _make_adapter_model(rank=2)
    fresh = _make_adapter_model(rank=2)
    with torch.no_grad():
        for mod in fresh.modules():
            if isinstance(mod, LowRankAdapter):
                nn.init.zeros_(mod.lora_a.weight)
                nn.init.zeros_(mod.lora_b.weight)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model, path)
        state = torch.load(path, map_location="cpu", weights_only=True)
        state["adapters"][1]["lora_a"] = torch.zeros(1, 1)
        torch.save(state, path)

        with pytest.raises(ValueError, match="shape mismatch"):
            load_adapter_state(fresh, path)

    assert all(
        torch.count_nonzero(mod.lora_a.weight).item() == 0
        and torch.count_nonzero(mod.lora_b.weight).item() == 0
        for mod in fresh.modules()
        if isinstance(mod, LowRankAdapter)
    )


def test_saved_file_is_loadable_with_weights_only():
    """Saved file must load cleanly with weights_only=True (no arbitrary pickle)."""
    model = _make_adapter_model(rank=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_adapter_state(model, path)
        # Should not raise
        state = torch.load(path, map_location="cpu", weights_only=True)
    assert state["format"] == "lora_adapter_state_v1"
    assert state["adapter_count"] == 6
    assert len(state["adapters"]) == 6
    for entry in state["adapters"]:
        assert "lora_a" in entry and "lora_b" in entry
        assert isinstance(entry["lora_a"], torch.Tensor)


def test_save_load_preserves_adapter_count_return():
    model = _make_adapter_model(rank=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "adapters.pt"
        save_result = save_adapter_state(model, path)
        fresh = _make_adapter_model(rank=2)
        load_result = load_adapter_state(fresh, path)
    assert save_result["adapter_count"] == load_result["adapter_count"]


def _make_dora_adapter_model(d: int = 8, layers: int = 2, rank: int = 2) -> nn.Module:
    model = _TinyModel(d=d, layers=layers)
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "v_proj", "o_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    add_low_rank_adapters(model, target_modules={"q_proj", "v_proj", "o_proj"}, rank=rank, alpha=float(rank * 2), use_dora=True)
    freeze_non_adapter_parameters(model)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowRankAdapter):
                nn.init.normal_(module.lora_a.weight)
                nn.init.normal_(module.lora_b.weight)
                nn.init.normal_(module.dora_m)
    return model


def test_dora_save_load_roundtrip():
    model = _make_dora_adapter_model(rank=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dora_adapters.pt"
        save_result = save_adapter_state(model, path)
        assert save_result["adapter_count"] == 6
        
        # Build fresh dora model
        fresh = _make_dora_adapter_model(rank=2)
        load_result = load_adapter_state(fresh, path)
        assert load_result["adapter_count"] == 6
        
        # Verify weight equality
        model_adapters = [m for m in model.modules() if isinstance(m, LowRankAdapter)]
        fresh_adapters = [m for m in fresh.modules() if isinstance(m, LowRankAdapter)]
        for ma, fa in zip(model_adapters, fresh_adapters):
            assert torch.allclose(ma.lora_a.weight, fa.lora_a.weight)
            assert torch.allclose(ma.lora_b.weight, fa.lora_b.weight)
            assert torch.allclose(ma.dora_m, fa.dora_m)


def test_load_dora_state_rejects_plain_lora_model_without_mutation():
    model = _make_dora_adapter_model(rank=2)
    fresh = _make_adapter_model(rank=2)
    fresh_adapters = [m for m in fresh.modules() if isinstance(m, LowRankAdapter)]
    assert all(module.use_dora is False and module.dora_m is None for module in fresh_adapters)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "dora_adapters.pt"
        save_adapter_state(model, path)
        with pytest.raises(ValueError, match="DoRA configuration mismatch"):
            load_adapter_state(fresh, path)

    assert all(module.use_dora is False and module.dora_m is None for module in fresh_adapters)


def _make_hgf_adapter_model(d: int = 8, layers: int = 2, rank: int = 2) -> nn.Module:
    model = _TinyModel(d=d, layers=layers)
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "v_proj", "o_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    add_low_rank_adapters(model, target_modules={"q_proj", "v_proj", "o_proj"}, rank=rank, alpha=float(rank * 2), use_dora=True, use_hgf=True)
    freeze_non_adapter_parameters(model)
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, LowRankAdapter):
                nn.init.normal_(module.lora_a.weight)
                nn.init.normal_(module.lora_b.weight)
                nn.init.normal_(module.dora_m)
                nn.init.normal_(module.hgf_gate)
    return model


def test_hgf_save_load_roundtrip():
    model = _make_hgf_adapter_model(rank=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hgf_adapters.pt"
        save_result = save_adapter_state(model, path)
        assert save_result["adapter_count"] == 6
        
        # Build fresh hgf model
        fresh = _make_hgf_adapter_model(rank=2)
        load_result = load_adapter_state(fresh, path)
        assert load_result["adapter_count"] == 6
        
        # Verify weight equality
        model_adapters = [m for m in model.modules() if isinstance(m, LowRankAdapter)]
        fresh_adapters = [m for m in fresh.modules() if isinstance(m, LowRankAdapter)]
        for ma, fa in zip(model_adapters, fresh_adapters):
            assert torch.allclose(ma.lora_a.weight, fa.lora_a.weight)
            assert torch.allclose(ma.lora_b.weight, fa.lora_b.weight)
            assert torch.allclose(ma.dora_m, fa.dora_m)
            assert torch.allclose(ma.hgf_gate, fa.hgf_gate)


def test_load_hgf_state_rejects_dora_only_model_without_mutation():
    model = _make_hgf_adapter_model(rank=2)
    fresh = _make_dora_adapter_model(rank=2)
    fresh_adapters = [m for m in fresh.modules() if isinstance(m, LowRankAdapter)]
    assert all(module.use_hgf is False and module.hgf_gate is None for module in fresh_adapters)

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "hgf_adapters.pt"
        save_adapter_state(model, path)
        with pytest.raises(ValueError, match="HGF configuration mismatch"):
            load_adapter_state(fresh, path)

    assert all(module.use_hgf is False and module.hgf_gate is None for module in fresh_adapters)

