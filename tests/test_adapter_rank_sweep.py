"""Tests for qwen_adapter_rank_sweep.py using tiny CPU models."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    add_low_rank_adapters,
    collect_low_rank_adapter_parameters,
    freeze_non_adapter_parameters,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)
from examples.qwen_adapter_rank_sweep import _extract_sweep_row, _rank_run_args


# ---------------------------------------------------------------------------
# Minimal stub to test rank arithmetic without running the full model
# ---------------------------------------------------------------------------

class _TinyLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        return self.q_proj(x) + self.v_proj(x)


def _make_tiny_compressed(d: int = 16, layers: int = 2, rank: int = 4) -> nn.Module:
    """Create a tiny compressed model with adapters for arithmetic tests."""
    model = nn.Sequential(*[_TinyLayer(d) for _ in range(layers)])
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "v_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    add_low_rank_adapters(model, target_modules={"q_proj", "v_proj"}, rank=rank, alpha=float(rank * 2))
    freeze_non_adapter_parameters(model)
    return model


# ---------------------------------------------------------------------------
# Rank arithmetic tests
# ---------------------------------------------------------------------------

def test_adapter_param_count_scales_with_rank():
    """Each doubling of rank should approximately double the adapter param count."""
    d = 32
    layers = 2
    counts = {}
    for rank in [4, 8, 16]:
        model = _make_tiny_compressed(d=d, layers=layers, rank=rank)
        params = collect_low_rank_adapter_parameters(model)
        counts[rank] = sum(p.numel() for p in params)

    # r8 should be ~2x r4, r16 should be ~2x r8
    assert counts[8] == pytest.approx(counts[4] * 2, rel=0.01)
    assert counts[16] == pytest.approx(counts[8] * 2, rel=0.01)


def test_adapter_param_count_formula():
    """For a single Linear(d,d) wrapped with LowRankAdapter(rank=r):
    lora_a: r * d  params
    lora_b: d * r  params
    total per adapter: 2 * r * d
    """
    d = 32
    rank = 4
    # 2 projections * 2 layers = 4 adapters
    model = _make_tiny_compressed(d=d, layers=2, rank=rank)
    params = collect_low_rank_adapter_parameters(model)
    total = sum(p.numel() for p in params)
    expected = 4 * 2 * rank * d  # 4 adapters, each 2 * rank * d
    assert total == expected


def test_frozen_non_adapter_params_not_trainable():
    model = _make_tiny_compressed(d=16, layers=1, rank=4)
    adapter_params = collect_low_rank_adapter_parameters(model)
    adapter_ids = {id(p) for p in adapter_params}
    for p in model.parameters():
        if id(p) in adapter_ids:
            assert p.requires_grad, "Adapter param should be trainable"
        else:
            assert not p.requires_grad, "Non-adapter param should be frozen"


def test_rank_run_args_overrides_rank_and_alpha():
    """_rank_run_args must set adapter_rank and adapter_alpha = rank * 2."""
    import argparse
    base = argparse.Namespace(
        adapter_rank=4,
        adapter_alpha=8.0,
        json_out=None,
        adapter_save_out=None,
    )
    for rank in [4, 8, 16]:
        args = _rank_run_args(base, rank, json_out=None)
        assert args.adapter_rank == rank
        assert args.adapter_alpha == float(rank * 2)


def test_rank_run_args_json_out_naming():
    """Per-rank JSON paths should include rank suffix."""
    import argparse
    base = argparse.Namespace(
        adapter_rank=4,
        adapter_alpha=8.0,
        json_out=None,
        adapter_save_out=None,
    )
    args = _rank_run_args(base, rank=8, json_out="artifacts/sweep.json")
    assert args.json_out.endswith("_r8.json")


def test_extract_sweep_row_handles_missing_keys_gracefully():
    """_extract_sweep_row must not crash on an empty/error report."""
    row = _extract_sweep_row(rank=4, report={})
    assert row["rank"] == 4
    assert row["adapter_params"] == 0
    assert row["best_val_recovery_pct"] == 0.0
