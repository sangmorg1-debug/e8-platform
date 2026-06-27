# Qwen Adapter Next-Experiment Setup - 2026-06-27 (session 3)

## Goal

Act on the four recommendations in the GPU rank-sweep doc (commit caa094a)
without running any GPU experiments in this session.  Prepare the tooling so
the next run can answer all four questions in one sweep.

Recommendations implemented:

1. Rank 8 with lower LR and stricter generation gate.
2. Adapters on selected projection families instead of all attention_gate.
3. Stronger natural data with held-out natural validation prompts.
4. Use 4-bit NF4 as the explicit target to beat.

## Changes

### examples/qwen_eval_corpus.py

Added `--natural-qa-val-count N` (default 0).

The first N natural QA records (before augmentation) are assigned to the
validation split instead of train.  Validation rows are never augmented.
This gives us a held-out domain-general generation signal that is separate
from the Project N engineering validation prompts.

Added `--include-heldout-natural-qa` as a compatibility alias for
`--include-natural-qa --natural-qa-val-count 8`, matching the original
experiment-design command.

All existing validation and test prompt rows are unchanged.

Generated v3 corpus with 8 held-out natural QA records:

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v3.jsonl --include-natural-qa --natural-qa-augmentations 4 --natural-qa-val-count 8 --train-prompt-augmentations 8 --min-records 120
```

Observed layout:

| Split | Records |
| --- | ---: |
| train | 590 |
| validation | 60 |
| test | 32 |

The 8 new natural validation rows are drawn from the science and math
categories (first 8 records of NATURAL_QA_RECORDS).

### examples/qwen_adapter_rank_sweep.py

Complete rewrite.  The sweep now supports three independent axes:

- `--ranks` (default: 4 8 16)
- `--lrs` (default: empty, single run at --adapter-lr, which defaults to 5e-4)
- `--families` (default: empty, single run at --target-family, which defaults to attention_gate)

All combinations are run as a cross-product: families x lrs x ranks.

New per-row field: `beats_nf4_f1` (True/False vs the recorded NF4 baseline).
The comparison table header shows the NF4 target explicitly.
The NF4 baseline constants are recorded in `NF4_BASELINE` at module level.
The summary JSON includes `nf4_baseline` for auditability.

The old `_rank_run_args` function is replaced by `_run_args(base_args, *, rank, lr, family, json_out)`.
Per-run JSON filenames auto-include rank, lr, and family labels.

`examples/qwen_adapter_experiment_sweep.py` is a thin compatibility wrapper
around this file so the design-doc command name remains valid without adding a
second sweep implementation.

### examples/qwen_adapter_smoke.py

`--corpus-jsonl` default changed from `qwen_eval_corpus_v1.jsonl` to
`qwen_eval_corpus_v2.jsonl`.  New runs default to the richer corpus.
v3 can be specified explicitly when using held-out natural val.

## Next Proof Runs

Targeted r8 LR sweep on v3 corpus with natural val and generation gate:

```powershell
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --ranks 8 --lrs 5e-4 2e-4 5e-5 --families attention_gate qkv --min-generation-score-to-continue 0.05 --summary-json-out artifacts\sweep_r8_lr_family_v3.json --json-out artifacts\sweep_r8_lr_family_v3.json
```

This runs 6 cells (1 rank x 3 lrs x 2 families) and stops any cell that
does not reach generation score 0.05 after the first eval checkpoint, saving
GPU time on collapsed runs.

Target to beat in each cell: held-out token F1 >= 0.1562 at VRAM <= 967 MB.

## Verification

- `python -m py_compile ...` all files: exit 0
- `benchmarks/qwen_eval_corpus_v3.jsonl`: 682 records, 590/60/32 splits
- `python -m pytest tests -q`: 126 passed, 0 failed
