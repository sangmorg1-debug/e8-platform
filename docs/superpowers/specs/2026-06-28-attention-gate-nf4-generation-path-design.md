# Attention Gate NF4 Generation Path Design

## Context

The previous Phase 5 correction invalidated the apparent QKV DSQ result and showed that current DAC sign/scale behavior should be shelved. The next useful path is not more MLP/down-projection recovery work. It is a clean comparison between the standard quantization baseline and the best `attention_gate` ternary-adapter path, scored by held-out generation quality.

The previous strongest v4 ternary artifact is `qkv`, not `attention_gate`. This pass deliberately tests `attention_gate` because it is the stronger architectural direction requested for the next phase: compress attention plus `gate_proj`, keep boundary layers full precision, and measure whether adapter/objective improvements can close the gap to boundary NF4.

## Goal

Produce a fresh, same-corpus evidence bundle for:

1. BF16 and boundary NF4 on `benchmarks/qwen_eval_corpus_v4.jsonl`.
2. A no-DSQ/no-DAC `attention_gate` LoRA baseline.
3. A small adapter/objective matrix around that baseline: DoRA, HGF, lambda warmup, and no teacher loss.

## Non-Goals

- Do not test DSQ in this pass.
- Do not test DAC in this pass.
- Do not compress MLP `up_proj` or `down_proj` in this pass.
- Do not claim real-world model quality unless the held-out generation metrics beat NF4 on the same v4 split.
- Do not optimize against validation loss alone.

## Fixed Evaluation Policy

All runs use:

- Model: `Qwen/Qwen3-0.6B`
- Corpus: `benchmarks/qwen_eval_corpus_v4.jsonl`
- Eval split: `validation`
- Generation split: `test`
- Final generation records: `28`
- Max new tokens: `32`
- Boundary policy: `--exclude-start-layers 2 --exclude-end-layers 2`
- Primary score: held-out generation quality from `source_generation_quality` or `generation_quality`
- Secondary scores: validation loss, recovery fraction, repetition metrics, semantic similarity when present, and peak VRAM

## Adapter Baseline Policy

The `attention_gate` adapter baseline uses:

- `--target-family attention_gate`
- `--adapter-rank 8`
- `--adapter-alpha 16`
- `--adapter-lr 5e-5`
- `--steps 112`
- `--eval-checkpoint-every 28`
- `--train-objective mixed-lm-qa-sft`
- `--mixed-qa-ratio 0.67`
- `--distill-weight 0.1`
- `--distill-temperature 2`
- `--distill-teacher-mode cached-lambda0`
- `--distill-token-mode context`
- `--checkpoint-selection generation`
- `--checkpoint-generation-split validation`
- `--checkpoint-generation-records 20`
- `--min-generation-score-to-continue 0.05`

## Matrix

Run exactly these adapter variants after the BF16/NF4 baseline:

| Artifact | Variant | Difference from baseline |
|---|---|---|
| `artifacts/attention_gate_path_lora_baseline_v4.json` | LoRA baseline | no extra flags |
| `artifacts/attention_gate_path_dora_v4.json` | DoRA | add `--use-dora` |
| `artifacts/attention_gate_path_hgf_v4.json` | HGF | add `--use-hgf` |
| `artifacts/attention_gate_path_lambda_warmup28_v4.json` | Lambda warmup | add `--lambda-warmup-steps 28` |
| `artifacts/attention_gate_path_no_distill_v4.json` | No teacher loss | set `--distill-weight 0.0` |

## Decision Rule

After all runs, compare every adapter row to boundary NF4 from the fresh baseline artifact.

The path is promising only if an `attention_gate` variant improves held-out generation quality and stays under 6GB peak allocated VRAM. It is competitive only if it beats boundary NF4 on held-out generation quality while staying under the same 6GB target. If no row beats NF4, the conclusion should say that clearly and preserve NF4 as the quality baseline.
