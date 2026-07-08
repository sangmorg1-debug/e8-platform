# Qwen Phase 5 DSQ/DAC Matrix (2026-06-28)

## Purpose

Run the four-cell Phase 5 GPU comparison requested after DSQ/DAC became mechanically ready:

- baseline QKV boundary ternary adapter
- QKV boundary + DSQ
- QKV boundary + DAC
- QKV boundary + DSQ + DAC

All cells used `benchmarks/qwen_eval_corpus_v4.jsonl`, boundary isolation (`--exclude-start-layers 2 --exclude-end-layers 2`), QKV target modules, rank 8 / alpha 16 adapters, 112 train steps, generation checkpoint selection on 20 validation prompts, and final held-out test generation on 28 test prompts.

Important correction: `target-family qkv` expands to `q_proj`, `k_proj`, and `v_proj`. DSQ is only enabled by Qwen surgery when `child_name == "down_proj"`. Therefore, the QKV "DSQ" cell below did **not** actually exercise DSQ. Treat it as a repeated QKV control run with run-to-run variance, not as evidence that DSQ improves QKV quality.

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

The apparent DSQ gain in this QKV matrix is not valid evidence for DSQ:

- QKV does not include `down_proj`
- Qwen surgery only applies DSQ to `down_proj`
- the "DSQ" row should be interpreted as a repeated QKV control run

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

The QKV matrix does not prove that DSQ narrows the NF4 gap. A real DSQ matrix must use a target family that includes `down_proj`, such as `attention_down` or `attention_gate_down`.

## Decision

Keep DSQ as an unproven candidate recovery hook and rerun it on a target family that includes `down_proj`.

Disable DAC by default and do not combine it into future training sweeps until a smaller diagnostic proves the correction sign, magnitude, and insertion point. The next DAC-specific test should be a no-training lambda-0/lambda-1 ablation over:

- subtract shift before `post_attention_layernorm`
- add shift before `post_attention_layernorm`
- subtract a scaled shift, e.g. 0.1x and 0.25x
- apply correction after attention output but before residual addition, if the architecture allows clean hooking

Do not spend long training runs on DAC again until that diagnostic shows it improves the immediate held-out loss/generation probe.

## Follow-Up: Real DSQ Target Check

The correction above required a real DSQ-positive run on a family that includes `down_proj`. I ran the same v4 held-out generation setup on `attention_down`, once without DSQ and once with `--use-dsq --dsq-alpha 0.5`.

Artifacts:

- `artifacts/phase5_real_dsq_attention_down_baseline_v4.json`
- `artifacts/phase5_real_dsq_attention_down_dsq_v4.json`

| Variant | Target Family | Ref Loss | Zero-Shot Loss | Trained Loss | Test F1 | Test Recall | 2-gram Rep. | Semantic Sim. | Early Stopped |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| No DSQ | `attention_down` | 5.82 | 13.27 | 10.20 | 0.0267 | 0.0210 | 0.1275 | 0.0914 | yes |
| DSQ | `attention_down` | 5.82 | 14.42 | 11.89 | 0.0026 | 0.0026 | 0.1565 | 0.0549 | yes |

Real DSQ on `down_proj` did not help. It made zero-shot loss, trained loss, and held-out generation quality worse, and both cells stopped at the first generation checkpoint. Current DSQ should not be treated as a recovery mechanism for `down_proj` compression.

## Follow-Up: DAC Sign/Scale Diagnostic

I added `scripts/diagnose_dac_sign_scale.py` so DAC can be tested without training. The script reloads a fresh model for each scale, applies the existing activation-shift report with a signed multiplier, and measures lambda-0 and lambda-1 loss on the v4 validation split.

Command:

```powershell
python scripts\diagnose_dac_sign_scale.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --target-family qkv `
  --exclude-start-layers 2 --exclude-end-layers 2 `
  --scales 0 0.1 -0.1 0.25 -0.25 1 -1 `
  --json-out artifacts\dac_sign_scale_diagnostic_qkv_v4.json
```

Artifact:

- `artifacts/dac_sign_scale_diagnostic_qkv_v4.json`

| DAC Scale | Lambda-0 Loss | Lambda-1 Loss | Delta L0 vs 0 | Delta L1 vs 0 | DAC Layers |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 5.8155 | 7.2644 | 0.0000 | 0.0000 | 0 |
| 0.10 | 5.8717 | 7.4447 | 0.0562 | 0.1803 | 28 |
| -0.10 | 5.9267 | 8.2929 | 0.1112 | 1.0285 | 28 |
| 0.25 | 6.7093 | 8.6257 | 0.8938 | 1.3613 | 28 |
| -0.25 | 6.6586 | 10.5537 | 0.8431 | 3.2893 | 28 |
| 1.00 | 12.3845 | 12.3873 | 6.5690 | 5.1229 | 28 |
| -1.00 | 16.5273 | 18.0063 | 10.7118 | 10.7419 | 28 |

Every nonzero DAC sign/scale worsened both the lambda-0 reference path and the lambda-1 compressed path. Full positive scale reproduces the earlier DAC collapse; full negative scale is worse. This means the current pre-`post_attention_layernorm` activation-shift correction should be shelved until the insertion point or calibration target is redesigned. Do not spend GPU training cycles on the current DAC form.
