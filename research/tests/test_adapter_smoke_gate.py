"""Focused tests for adapter smoke training gates."""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_adapter_smoke import run_adapter_training_steps


class TinyCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(16, 4)
        self.proj = nn.Linear(4, 16)

    def forward(self, input_ids, labels=None):
        logits = self.proj(self.embedding(input_ids))
        return SimpleNamespace(loss=logits.mean(), logits=logits)


def test_generation_gate_stops_after_first_low_scoring_checkpoint():
    model = TinyCausalLM()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    batch_pool = torch.tensor([[1, 2, 3], [4, 5, 6]], dtype=torch.long)

    def low_generation_quality(_model):
        return {
            "exact_substring_rate": 0.0,
            "avg_token_overlap_f1": 0.0,
            "avg_expected_token_recall": 0.0,
        }

    report = run_adapter_training_steps(
        model,
        optimizer,
        batch_pool,
        steps=5,
        batch_size=1,
        eval_batches=batch_pool,
        reference_loss=1.0,
        zero_shot_loss=2.0,
        eval_checkpoint_every=1,
        distill_weight=0.0,
        distill_temperature=2.0,
        distill_teacher_mode="cached-lambda0",
        distill_token_mode="context",
        eval_generation_fn=low_generation_quality,
        checkpoint_selection="generation",
        min_generation_score_to_continue=0.1,
    )

    assert report["stopped_early"] is True
    assert report["stopped_early_at_step"] == 1
    assert len(report["losses"]) == 1
    assert len(report["eval_checkpoints"]) == 1
