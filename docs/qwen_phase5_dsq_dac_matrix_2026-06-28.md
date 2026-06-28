# Qwen Phase 5 DSQ/DAC Matrix (2026-06-28)

## Purpose

Run the actual four-cell Phase 5 GPU comparison requested after DSQ/DAC became mechanically ready:

- baseline QKV boundary ternary adapter
- QKV boundary + DSQ
- QKV boundary + DAC
- QKV boundary + DSQ + DAC

All cells used `benchmarks/qwen_eval_corpus_v4.jsonl`, boundary isolation (`--exclude-start-layers 2 --exclude-end-layers 2`), QKV target modules, rank 8 / alpha 16 adapters, 112 train steps, generation checkpoint selection on 20 validation prompts, and final held-out test generation on 28 test prompts.

## Common Command Shape

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 `
  --steps 112 --eval-checkpoint-every 28 `
  --exclude-start-layers 2 --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation --checkpoint-generation-records 20 `
  --generation-split test --generation-records 28 `
  --max-new-tokens 32 --checkpoint-max-new-tokens 32 `
  --min-generation-score-to-continue 0.05
```

Variant flags:

- DSQ: `--use-dsq --dsq-alpha 0.5`
- DAC: `--dac-report artifacts\activation_shift_report.json`

## Artifacts

- `artifacts/phase5_matrix_baseline_qkv_boundary_v4.json`
- `artifacts/phase5_matrix_dsq_qkv_boundary_v4.json`
- `artifacts/phase5_matrix_dac_qkv_boundary_v4.json`
- `artifacts/phase5_matrix_dsq_dac_qkv_boundary_v4.json`

## Results

| Variant | Test Loss | Test F1 | Test Recall | Exact | 2-gram Rep. | 3-gram Rep. | Semantic Sim. | Peak MB | Elapsed sec | Best Step | Best Val Score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 6.46 | 0.1599 | 0.2372 | 0.0000 | 0.4010 | 0.3070 | 0.2607 | 1775.61 | 389.34 | 84 | 0.3637 |
| DSQ | 6.45 | **0.1811** | **0.2752** | 0.0000 | **0.3257** | **0.2480** | **0.3022** | 1775.61 | 393.05 | 84 | 0.3386 |
| DAC | 9.27 | 0.0779 | 0.0852 | 0.0000 | 0.6508 | 0.5961 | 0.0517 | 1775.67 | 392.94 | 112 | 0.1228 |
| DSQ + DAC | 9.55 | 0.0723 | 0.0832 | 0.0000 | 0.5961 | 0.5377 | 0.0566 | 1775.67 | 362.44 | 84 | 0.1306 |

Loss columns are from `source_adapter_lambda1.loss`. Generation metrics are from `source_generation_quality` on the held-out v4 test split.

## Interpretation

DSQ is directionally useful on this run:

- held-out test F1 improved from `0.1599` to `0.1811`
- expected-token recall improved from `0.2372` to `0.2752`
- semantic similarity improved from `0.2607` to `0.3022`
- repetition dropped from `0.4010` to `0.3257` on 2-grams

DAC is not usable in its current form:

- applying DAC changed the lambda-0 reference path from `5.82` loss to about `12.38` loss
- generated text collapsed into repeated stopwords and punctuation
- adding DSQ on top of DAC did not recover quality

The most likely issue is not runtime mechanics; it is correction semantics. The current DAC wrapper subtracts the calibrated shift before `post_attention_layernorm`, and the report was calibrated from ternary-vs-lambda0 activation input differences. This placement/sign/magnitude currently overcorrects the model.

## Baseline-To-Beat Context

The v4 boundary NF4 reference remains stronger:

| Model | Test F1 | Test Recall | Exact | Peak MB |
|---|---:|---:|---:|---:|
| Boundary NF4 4-bit | 0.2253 | 0.4261 | 0.0714 | 1258.42 |
| Best Phase 5 ternary cell, DSQ | 0.1811 | 0.2752 | 0.0000 | 1775.61 |

DSQ narrows the gap but does not beat NF4.

## Decision

Keep DSQ as the new candidate recovery hook for further experiments.

Disable DAC by default and do not combine it into future training sweeps until a smaller diagnostic proves the correction sign, magnitude, and insertion point. The next DAC-specific test should be a no-training lambda-0/lambda-1 ablation over:

- subtract shift before `post_attention_layernorm`
- add shift before `post_attention_layernorm`
- subtract a scaled shift, e.g. 0.1x and 0.25x
- apply correction after attention output but before residual addition, if the architecture allows clean hooking

Do not spend long training runs on DAC again until that diagnostic shows it improves the immediate held-out loss/generation probe.
