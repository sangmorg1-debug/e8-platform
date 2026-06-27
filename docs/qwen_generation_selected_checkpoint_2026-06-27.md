# Qwen Generation-Selected Checkpoint Gate - 2026-06-27

## Goal

Make held-out generation quality a checkpoint-selection signal instead of
selecting only by validation loss/recovery.

This does not train on held-out prompts. It evaluates validation prompt records
at eval checkpoints, computes a deterministic generation score, and restores the
checkpoint with the best held-out generation score. Validation loss remains in
the report and is used only as a tie-breaker after generation score.

## Implementation

Added checkpoint generation controls:

```powershell
--checkpoint-selection generation
--checkpoint-generation-split validation
--checkpoint-generation-records 4
--checkpoint-max-new-tokens 32
```

`run_tiny_training_steps()` now accepts an optional generation-eval callback.
Each eval checkpoint can include:

- `generation_quality`
- `generation_selection_score`

The selection score is:

```text
exact_substring_rate + avg_token_overlap_f1 + avg_expected_token_recall
```

Long pack-smoke runs above 112 steps now reject loss-only checkpoint selection.

## Proof Command

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-batches 24 --eval-batches 8 --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --compare-e8-embeddings --json-out artifacts\qwen_attention_gate_generation_selected_pack_e8_smoke.json --pack-out artifacts\qwen_attention_gate_generation_selected_projection_only_packed.pt --e8-pack-out artifacts\qwen_attention_gate_generation_selected_projection_plus_e8_packed.pt --max-loss-delta 0.08
```

## Result

| Metric | Value |
| --- | ---: |
| Selected checkpoint | step 84 |
| Selected validation generation score | 0.1711 |
| Selected validation recovery | 77.49% |
| Source validation loss | 8.1058 |
| Projection-only reload validation loss | 8.1071 |
| Projection-only reload loss delta | 0.0013 |
| E8 embedding loss delta vs projection-only | 0.0002 |
| Peak training/pack VRAM | 4788.85 MB |

For comparison, loss/recovery-only selection previously chose step 112 with
78.76% recovery. Generation selection chose step 84 because its validation
generation score was slightly better.

## Held-Out Test Generation

The final held-out test prompt quality is still poor:

| Metric | Source | Projection-only reload |
| --- | ---: | ---: |
| exact-substring rate | 0.00 | 0.00 |
| avg token-overlap F1 | 0.0143 | 0.0172 |
| avg expected-token recall | 0.0167 | 0.0167 |

The completions still collapse into repeated `the` and `1` tokens. Generation
checkpoint selection correctly changed which checkpoint was restored, but it did
not produce usable generation.

## Interpretation

The gate is now measuring the right thing, and it is allowed to disagree with
loss. That is the useful infrastructure improvement.

The model-quality conclusion is negative: checkpoint selection alone is not
enough. The next improvement needs a training objective or data change that is
actually connected to prompt completion behavior, such as supervised
prompt-answer rows in the train split, cached-teacher KL on prompt contexts, or
a separate anti-collapse penalty. Longer training should wait until that
objective exists.
