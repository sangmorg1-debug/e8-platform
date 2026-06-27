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
from examples.qwen_adapter_rank_sweep import NF4_BASELINE, _extract_sweep_row, _run_args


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
    """_run_args must set adapter_rank and adapter_alpha = rank * 2."""
    import argparse
    base = argparse.Namespace(
        adapter_rank=4,
        adapter_alpha=8.0,
        adapter_lr=5e-4,
        target_family="attention_gate",
        json_out=None,
        adapter_save_out=None,
    )
    for rank in [4, 8, 16]:
        args = _run_args(base, rank=rank)
        assert args.adapter_rank == rank
        assert args.adapter_alpha == float(rank * 2)


def test_rank_run_args_json_out_naming():
    """Per-run JSON paths should include rank suffix."""
    import argparse
    base = argparse.Namespace(
        adapter_rank=4,
        adapter_alpha=8.0,
        adapter_lr=5e-4,
        target_family="attention_gate",
        json_out=None,
        adapter_save_out=None,
    )
    args = _run_args(base, rank=8, json_out="artifacts/sweep.json")
    assert args.json_out.endswith("_r8.json")


def test_run_args_overrides_lr_family_and_json_label():
    import argparse
    base = argparse.Namespace(
        adapter_rank=4,
        adapter_alpha=8.0,
        adapter_lr=5e-4,
        target_family="attention_gate",
        json_out=None,
        adapter_save_out="artifacts/adapter.pt",
    )

    args = _run_args(
        base,
        rank=8,
        lr=2e-4,
        family="qkv",
        json_out="artifacts/sweep.json",
    )

    assert args.adapter_rank == 8
    assert args.adapter_alpha == 16.0
    assert args.adapter_lr == 2e-4
    assert args.target_family == "qkv"
    assert args.adapter_save_out is None
    assert args.json_out.endswith("_r8_lr2e-4_qkv.json")


def test_extract_sweep_row_handles_missing_keys_gracefully():
    """_extract_sweep_row must not crash on an empty/error report."""
    row = _extract_sweep_row(report={}, rank=4)
    assert row["rank"] == 4
    assert row["adapter_params"] == 0
    assert row["best_val_recovery_pct"] == 0.0


def test_extract_sweep_row_includes_sweep_axes_and_nf4_result():
    report = {
        "training": {
            "best_eval_checkpoint": {
                "recovered_zero_shot_regression_fraction": 0.75,
                "generation_selection_score": 0.12345,
            }
        },
        "source_generation_quality": {
            "avg_token_overlap_f1": 0.2,
            "avg_expected_token_recall": 0.33333,
        },
        "source_peak": {"peak_allocated_mb": 900.0},
        "trainable_adapter_parameters": 42,
    }

    row = _extract_sweep_row(report=report, rank=8, lr=5e-5, family="attention_gate")

    assert row["rank"] == 8
    assert row["lr"] == 5e-5
    assert row["target_family"] == "attention_gate"
    assert row["adapter_params"] == 42
    assert row["best_val_recovery_pct"] == 75.0
    assert row["best_generation_score"] == 0.1235
    assert row["held_out_token_f1"] == 0.2
    assert row["held_out_expected_token_recall"] == 0.3333
    assert row["peak_allocated_mb"] == 900.0
    assert row["beats_nf4_f1"] is True


def test_nf4_baseline_tracks_v3_validation_baseline():
    """NF4 target should match the 12-record v3 baseline artifact."""
    assert NF4_BASELINE["held_out_token_f1"] == 0.1562
    assert NF4_BASELINE["peak_allocated_mb"] == 967.23
