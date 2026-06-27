# Qwen Adapter Persistence, Rank Sweep, and Baseline Follow-Up - 2026-06-27

## Goal

Extend the adapter path after the first low-rank proof crossed 70% validation
recovery but still failed held-out generation quality.

This pass adds five pieces:

1. adapter save/reload,
2. 8-bit and 4-bit bitsandbytes baseline paths,
3. adapter rank sweep tooling,
4. a natural QA train-only corpus expansion,
5. a generation-score gate for longer adapter runs.

## Adapter Persistence

Added to `neuro_symbolic/qwen_surgery.py`:

- `save_adapter_state(model, path)`
- `load_adapter_state(model, path)`

The saved adapter file uses:

```text
format = lora_adapter_state_v1
```

The loader now validates the format tag, adapter count, adapter names, rank, and
tensor shapes before copying any weights. This matters because a partial failed
load would silently mutate a model and make the save/reload proof unreliable.

`examples/qwen_adapter_smoke.py` now accepts:

```powershell
--adapter-save-out artifacts\best_adapter.pt
```

When set, the script saves the selected adapter state, reloads it into a fresh
compressed Qwen model with matching adapters, and reports the reload loss delta.

## Baseline Comparison

`examples/qwen_baseline_compare.py` now includes:

```powershell
--include-bitsandbytes-8bit
--include-bnb-4bit
```

The 8-bit path patches `nn.Module.set_submodule` when running on a PyTorch build
where bitsandbytes expects that method but it is missing. The 4-bit path uses a
separate NF4 configuration:

```text
load_in_4bit=True
bnb_4bit_quant_type=nf4
bnb_4bit_compute_dtype=torch.bfloat16
bnb_4bit_use_double_quant=True
```

These are code paths only in this commit; the actual GPU baseline proof still
needs to be run and recorded.

## Rank Sweep

Added:

```text
examples/qwen_adapter_rank_sweep.py
```

It reuses the adapter smoke CLI and sweeps ranks such as:

```powershell
python examples\qwen_adapter_rank_sweep.py --ranks 4 8 16 --summary-json-out artifacts\rank_sweep.json
```

Per-rank alpha is set to `rank * 2`, keeping the adapter scaling factor stable.
The script extracts:

- trainable adapter parameters,
- best validation recovery,
- best generation selection score,
- held-out token F1,
- held-out expected-token recall,
- peak allocated VRAM.

## Natural QA Corpus

`examples/qwen_eval_corpus.py` now includes 30 natural QA records across science,
math, geography, history, language, and common knowledge. These records and
their augmentations are train-only.

Generated v2 corpus:

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v2.jsonl --include-natural-qa --natural-qa-augmentations 4 --train-prompt-augmentations 8 --min-records 120
```

Observed layout:

| Split | Records | Prompt rows |
| --- | ---: | ---: |
| train | 630 | 483 |
| validation | 52 | 12 |
| test | 32 | 12 |

No `nat-*` or `nat-aug-*` records appear outside the train split.

## Longer-Run Generation Gate

`examples/qwen_adapter_smoke.py` now accepts:

```powershell
--min-generation-score-to-continue FLOAT
```

The implementation stops training after the first eval checkpoint if that
checkpoint's generation selection score is below the threshold. The JSON report
includes:

```text
training.stopped_early
training.stopped_early_at_step
training.stopped_early_reason
stopped_early
```

## Verification Corrections

Two issues were found during the Codex verification pass and fixed before this
work was committed:

- adapter loading originally ignored saved module names and could partially copy
  weights before failing on a later mismatch,
- the generation gate originally reported `stopped_early` only after the full
  run had already completed.

Focused regression tests now cover both cases.

## Next Proof Runs

The code is ready for the next GPU measurements:

```powershell
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --ranks 4 8 16 --summary-json-out artifacts\rank_sweep_v2.json
```

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-save-out artifacts\best_adapter_r8.pt --json-out artifacts\adapter_r8_v2_save_reload.json
```

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --include-bitsandbytes-8bit --include-bnb-4bit --json-out artifacts\qwen_baseline_compare_v2_bnb.json
```

These runs should be recorded before making any new quality claims.
