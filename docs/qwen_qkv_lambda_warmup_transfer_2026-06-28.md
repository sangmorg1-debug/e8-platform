# QKV Lambda Warmup Transfer Result - 2026-06-28

## Question

Does the only useful signal from the `attention_gate` path, `lambda_warmup28`,
transfer to the stronger prior `qkv` boundary path?

The decision rule was:

- If `qkv + lambda_warmup28` improves held-out generation quality over the
  prior best `qkv` run, continue with small warmup ablations.
- If it does not improve held-out generation quality, stop schedule/objective
  tweaks and pivot to adapter-on-packed ternary.

## Command

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 112 `
  --eval-checkpoint-every 28 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 20 `
  --generation-split test `
  --generation-records 28 `
  --max-new-tokens 32 `
  --checkpoint-max-new-tokens 32 `
  --min-generation-score-to-continue 0.05 `
  --lambda-warmup-steps 28 `
  --json-out artifacts\qkv_path_lambda_warmup28_v4.json
```

The recorded lambda history confirms a 28-step ramp:

- first values: `0.0`, `0.03571428571428571`, `0.07142857142857142`,
  `0.10714285714285714`, `0.14285714285714285`
- step 28/29 transition: `0.9642857142857143`, `1.0`
- final values: `1.0`, `1.0`, `1.0`

## Results

| Run | Loss | Test F1 | Test Recall | Exact | Rep-2 | Rep-3 | Semantic | Peak VRAM | Early Stop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Prior `qkv` best | 6.4486 | 0.1680 | 0.2712 | 0.0000 | n/a | n/a | n/a | 2492.63 MB | false |
| `qkv + lambda_warmup28` | 6.2933 | 0.1452 | 0.2355 | 0.0000 | 0.3791 | 0.2901 | 0.2728 | 1775.61 MB | false |
| NF4 baseline | 5.8490 | 0.2345 | 0.4328 | 0.0714 | 0.2111 | 0.1499 | 0.4867 | 1345.97 MB | n/a |

Checkpoint behavior:

| Checkpoint | Validation Loss | Recovery |
| ---: | ---: | ---: |
| 28 | 7.0323 | 0.1602 |
| 56 | 6.4531 | 0.5599 |
| 84 | 6.3134 | 0.6563 |
| 112 | 6.2933 | 0.6702 |

The final checkpoint was selected by held-out validation generation score:
`0.358128377781871`.

## Decision

`lambda_warmup28` improved the `qkv` validation/loss trajectory, but it did not
improve the held-out test generation result that matters. Test F1 dropped from
`0.1680` to `0.1452`, recall dropped from `0.2712` to `0.2355`, and the model
remained far behind NF4 on F1, recall, semantic similarity, repetition, and
exact match.

Do not run warmup `14`/`56` ablations yet. The next path should be
adapter-on-packed ternary, because the current training graph may still be
recovering a path that does not match the packed inference path closely enough.
