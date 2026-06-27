# Qwen Targeted Adapter Sweep v3 - 2026-06-27

## Command

```powershell
python examples\qwen_adapter_rank_sweep.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl `
  --ranks 8 `
  --lrs 5e-4 2e-4 5e-5 `
  --families attention_gate qkv `
  --min-generation-score-to-continue 0.05 `
  --summary-json-out artifacts\sweep_r8_lr_family_v3.json `
  --json-out artifacts\sweep_r8_lr_family_v3.json
```

## Context

Corpus: `benchmarks/qwen_eval_corpus_v3.jsonl`

- 682 total rows
- 590 train rows
- 60 validation rows
- 32 test rows
- 8 natural QA rows held out in validation

Rank: 8

Baseline target recorded in the sweep summary:

- 4-bit NF4 held-out token F1: `0.1562`
- 4-bit NF4 peak allocated VRAM: `967.23 MB`

## Results

| family | lr | recovery % | gen score | held-out F1 | recall | peak MB | early stop | beats NF4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| attention_gate | 5e-05 | 67.4 | 0.1588 | 0.0452 | 0.0409 | 1734.65 | False | False |
| attention_gate | 0.0002 | 70.19 | 0.0 | 0.0 | 0.0 | 1734.65 | True | False |
| attention_gate | 0.0005 | 71.19 | 0.0287 | 0.0 | 0.0 | 1734.65 | True | False |
| qkv | 5e-05 | 40.54 | 0.1345 | 0.0894 | 0.095 | 1704.33 | False | False |
| qkv | 0.0002 | 52.87 | 0.1538 | 0.0375 | 0.0417 | 1704.33 | False | False |
| qkv | 0.0005 | 54.34 | 0.22 | 0.0834 | 0.1082 | 1704.33 | False | False |

Artifacts:

- `artifacts/sweep_r8_lr_family_v3.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr5e-5_attention_gate.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr2e-4_attention_gate.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr5e-4_attention_gate.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr5e-5_qkv.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr2e-4_qkv.json`
- `artifacts/sweep_r8_lr_family_v3_r8_lr5e-4_qkv.json`

## Interpretation

No cell beat the recorded NF4 held-out token F1 target. The best held-out F1
was `0.0894` from `qkv` at `5e-5`, roughly 57% of the recorded v3 NF4 F1.

Every cell stayed comfortably under the 6 GB consumer-GPU target. Peak allocated
VRAM was about `1.70-1.73 GB` during these adapter training runs.

The sweep separates two failure modes:

- `attention_gate` can recover validation loss above 70%, but higher learning
  rates collapse generation quality. The best recovery row, `attention_gate`
  at `5e-4`, had held-out F1 `0.0`.
- `qkv` produces more word-like generations and the best held-out F1 in this
  sweep, but it recovers much less of the zero-shot regression.

This means validation-loss recovery is not a sufficient optimization target for
the current adapter path. Held-out generation quality should remain the primary
gate.

## Next Experiments

1. Run a v3 full/bfloat16 plus 8-bit/4-bit baseline comparison so the NF4 target
   is measured on the exact same v3 corpus.
2. Increase held-out generation evaluation coverage beyond 4 records per
   checkpoint before trusting small F1 differences.
3. Try target families between the two extremes: `qkv + o_proj`,
   `qkv + gate_proj`, and possibly adapters on `o_proj` without ternarizing the
   MLP gate.
4. Try lower-risk objectives for the `qkv` family: lower supervised QA pressure,
   lower learning rate with more steps, and reduced or staged distillation.
5. Do not run longer training on `attention_gate` at higher LR until generation
   collapse is addressed.
