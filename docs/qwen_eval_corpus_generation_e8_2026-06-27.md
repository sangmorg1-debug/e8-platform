# Qwen Eval Corpus, Generation Probe, and E8 Damage Check - 2026-06-27

## Decision

Use `attention_gate + cached-lambda0 distill_weight=2` as the Qwen compression
baseline. Do not pursue full-ternary-everything in this pass.

## New Held-Out Corpus

Generated with:

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v1.jsonl --min-records 120
```

Original E8-gate proof layout:

| Split | Records |
| --- | ---: |
| train | 147 |
| validation | 46 |
| test | 32 |

The corpus was later regenerated in the QA-SFT, mixed-objective, and
adapter/baseline passes so prompt rows could exist in the train split and the
train side could be augmented without contaminating validation or test. Current
checked-in layout:

| Split | Records |
| --- | ---: |
| train | 480 |
| validation | 52 |
| test | 32 |

The corpus is deterministic and local. It is built from Project N docs plus
curated prompt/expected rows. It is not a public benchmark, but it is large
enough to replace the old tiny scratch fixture for engineering gates.

Prompt rows now exist in all splits so answer-supervised training can use train
prompts while generation checkpointing and final quality checks still use
held-out prompts:

| Split | Prompt rows |
| --- | ---: |
| train | 333 |
| validation | 12 |
| test | 12 |

The measured E8 results below were collected against the original proof layout.
The QA-SFT, mixed-objective, adapter, and baseline-comparison reports record the
later regenerated corpus results.

## Proof Command

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-batches 24 --eval-batches 8 --generation-records 4 --max-new-tokens 32 --compare-e8-embeddings --json-out artifacts\qwen_attention_gate_eval_corpus_pack_e8_smoke.json --pack-out artifacts\qwen_attention_gate_eval_corpus_projection_only_packed.pt --e8-pack-out artifacts\qwen_attention_gate_eval_corpus_projection_plus_e8_packed.pt --max-loss-delta 0.08
```

## Measured Results

| Metric | Value |
| --- | ---: |
| Lambda 0 reference validation loss | 6.4451 |
| Zero-shot lambda 1 validation loss | 13.8218 |
| Best validation checkpoint | step 112 |
| Best held-out recovery | 78.76% |
| Source packed lambda 1 validation loss | 8.0121 |
| Projection-only reload validation loss | 8.0188 |
| Projection-only reload delta | 0.0067 |
| E8 embedding loss delta vs projection-only reload | 0.0097 |
| Source peak VRAM during train+pack | 4788.85 MB |
| Projection-only reload peak VRAM | 2426.54 MB |
| Projection+E8 reload peak VRAM | 3617.73 MB |

The projection-only pack/reload equivalence still holds on the larger held-out
corpus. E8 embedding compression reloads successfully after the dtype-cache fix
and adds only about 0.01 validation loss on this short proof.

## Generation Quality Result

The generation probe is intentionally deterministic lexical scoring, not an LLM
judge.

| Metric | Source/reloaded/E8 |
| --- | ---: |
| exact-substring rate | 0.00 |
| average token-overlap F1 | 0.0204 |
| average expected-token recall | 0.0298 |

All four held-out generation prompts produced the same degenerate completion:
repeated `the` tokens. This is the important negative result. The loss gate says
the hybrid target recovers the validation loss regression, but generation quality
is not usable yet.

## Bug Found and Fixed

The first E8 reload failed with a dtype mismatch in `hadamard_rotation()`.
Root cause: the Hadamard cache was keyed only by dimension, so a bf16 matrix
could be reused for a float32 reconstruction. The cache is now keyed by
`(dimension, dtype)`, with a regression test in `tests/test_lattice.py`.

## Next Gate

Do not run longer training blindly. The next longer run should:

1. keep the same held-out corpus split policy,
2. track generation quality every checkpoint or at least every selected best
   checkpoint,
3. stop if generation collapse persists even when validation loss improves.
