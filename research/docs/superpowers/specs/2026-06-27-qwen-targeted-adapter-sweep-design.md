# Qwen Targeted Adapter Sweep Design - 2026-06-27

## Purpose

The latest GPU proof showed that Project N's compressed adapter path is
mechanically sound but not competitive with standard quantization yet.

Current evidence:

- Rank-8 compressed adapter: validation loss `8.2362`, held-out F1 `0.1019`.
- bitsandbytes 4-bit NF4: validation loss `5.9023`, held-out F1 `0.1679`.
- bitsandbytes 8-bit: validation loss `5.8359`, held-out F1 `0.2013`.

This pass should improve the compressed path by changing architecture and
objective choices, not by blindly increasing training length.

## Success Criteria

The pass is successful if it produces one of these outcomes:

1. A compressed adapter configuration beats the previous rank-8 adapter on
   held-out generation quality while keeping validation recovery at or above
   `70%`.
2. A compressed adapter configuration reaches at least `80%` of the 4-bit NF4
   held-out token F1 measured on the same corpus, or beats 4-bit NF4 outright.
3. A clear negative result identifies that the current compressed adapter
   recipe is not closing the gap, with enough evidence to justify a larger
   architecture or data change.

The pass must not claim real-world model quality unless held-out generation is
visibly useful and competitive with NF4.

## Approach

Use rank 8 as the main adapter size because it was the best balanced result in
the previous sweep: it stayed above `70%` validation recovery, improved
generation relative to rank 4, and avoided the rank-16 validation regression.

Run two smaller sweeps:

1. **Target-family sweep**
   - `attention_gate` as the existing baseline.
   - `attention` to test whether `gate_proj` is causing generation damage.
   - `gate` to test whether only the MLP gate can recover useful behavior.
   - `qkv` to isolate attention input projections.
   - `output` to isolate attention output projection.

2. **Lower-risk objective sweep**
   - Rank 8, `attention_gate`.
   - Lower adapter learning rates: `2e-4` and `1e-4`.
   - Lower context distillation weight: `0.25`.
   - Use generation early-stop so obviously collapsed runs stop after the first
     checkpoint.

The two sweeps are intentionally short. They are triage experiments to find a
better direction, not final model training.

## Natural Held-Out QA

The existing v2 corpus added natural QA rows only to the train split. That helps
training, but it does not prove natural QA generalization.

This pass adds a small, deterministic natural QA held-out set:

- validation natural QA rows for checkpoint selection,
- test natural QA rows for final quality measurement,
- no overlap between train natural QA prompts and held-out natural QA prompts.

The corpus builder should make split ownership explicit so future changes do not
leak held-out prompts into training.

## Components

### `examples/qwen_eval_corpus.py`

Extend corpus generation with natural held-out QA records.

Required behavior:

- Existing `qwen_eval_corpus_v2.jsonl` behavior remains reproducible unless the
  new held-out option is enabled.
- Natural held-out rows have stable IDs and split labels.
- Train-only augmentations do not apply to validation or test natural QA rows.

### `examples/qwen_adapter_experiment_sweep.py`

Add a small sweep runner that calls `run_adapter_smoke()` with structured
experiment cases.

Each case should define:

- name,
- target family,
- adapter rank,
- adapter alpha,
- adapter learning rate,
- distillation weight,
- distillation token mode,
- early-stop threshold,
- JSON output path.

The sweep should write:

- per-case JSON reports,
- a compact summary JSON,
- a console table with validation recovery, generation score, held-out F1,
  held-out recall, validation loss, and peak VRAM.

### Existing `examples/qwen_adapter_smoke.py`

Reuse this for the actual training/evaluation. Do not duplicate model loading,
adapter training, generation scoring, or save/reload logic in the new sweep
runner.

### Existing `examples/qwen_baseline_compare.py`

Use the existing NF4 result as the baseline to beat. The new sweep summary
should include optional fields for the NF4 comparison target so the report can
show whether a case beats or trails it.

## Data Flow

1. Generate a v3 corpus with natural held-out QA.
2. Run baseline comparison on the v3 corpus before interpreting adapter results.
3. Run targeted adapter cases through `run_adapter_smoke()`.
4. Extract per-case metrics into a summary.
5. Write a proof doc comparing:
   - previous rank-8 adapter,
   - new best adapter case,
   - 4-bit NF4,
   - 8-bit bitsandbytes.

## Error Handling

- If a case fails with OOM or a model-loading error, record the case as
  `status: error` in the summary and continue to the next case.
- If a generation early-stop fires, record `stopped_early: true` and include the
  early-stop reason in the summary row.
- If the v3 corpus contains held-out prompt leakage into train, fail corpus
  generation tests.
- If no case improves over the previous rank-8 adapter, document that as a
  negative result.

## Testing

Use test-first implementation for all behavior changes.

Required tests:

- Corpus builder emits natural QA rows across train, validation, and test when
  enabled.
- Natural train augmentations do not apply to held-out natural QA rows.
- Corpus builder can disable held-out natural QA for backwards-compatible v2
  generation.
- Sweep case builder creates the expected target-family and lower-learning-rate
  cases.
- Sweep summary extraction handles successful reports, stopped-early reports,
  and error reports.
- Sweep runner writes per-case paths deterministically without running the real
  Qwen model in unit tests.

Full verification before completion:

```powershell
python -m py_compile examples\qwen_eval_corpus.py examples\qwen_adapter_experiment_sweep.py examples\qwen_adapter_smoke.py
python -m pytest tests -q
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v3.jsonl --include-natural-qa --include-heldout-natural-qa --natural-qa-augmentations 4 --train-prompt-augmentations 8 --min-records 120
```

GPU proof runs are separate from unit verification and should be recorded in a
new `docs/qwen_*.md` proof document after they complete.

## Non-Goals

- No longer training run in this pass.
- No new optimizer.
- No new quantization kernel.
- No claim that compressed adapters beat standard quantization unless the
  measured artifacts show it.
- No Git-tracked binary model checkpoints.

## Implementation Sequence

The first implementation plan should prioritize the sweep and corpus plumbing.
After that, the GPU run order should be:

1. generate v3 corpus,
2. run v3 NF4/8-bit baseline,
3. run target-family sweep,
4. run lower-risk objective sweep only if the target-family sweep does not find
   a clear winner.
