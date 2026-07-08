# Qwen Boundary Isolation Sweep - 2026-06-27

## Context

This pass tested whether preserving decoder boundary layers improves the Qwen3-0.6B compressed adapter path. The code fix immediately before these runs was:

- `aa78dae Fix boundary isolation empty selections`

That fix matters because an all-excluded decoder slice previously fell back to targeting the whole model. The regression test now distinguishes:

- `None`: no decoder stack found, so legacy whole-model fallback is allowed.
- `[]`: decoder stack found, but exclusions selected zero layers, so no targets are swapped or wrapped.

## Fixed Regression

Verification:

```powershell
python -m pytest tests\test_boundary_isolation.py -q
python -m py_compile neuro_symbolic\qwen_surgery.py tests\test_boundary_isolation.py examples\qwen_adapter_smoke.py examples\qwen_adapter_rank_sweep.py
python -m pytest tests -q
```

Result:

- `tests\test_boundary_isolation.py`: 6 passed
- Full suite: 133 passed, 3 warnings

## Sweep Setup

Shared settings:

- Corpus: `benchmarks/qwen_eval_corpus_v3.jsonl`
- Family: `qkv`
- Rank: `8`
- LR: `2e-4`
- Objective: `mixed-lm-qa-sft`
- Teacher: cached lambda-zero distillation
- Gate: `--min-generation-score-to-continue 0.05`
- NF4 v3 target: held-out token F1 `0.1562`, peak allocated VRAM `967.23 MB`

Commands:

```powershell
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --ranks 8 --lrs 2e-4 --families qkv --exclude-end-layers 2 --min-generation-score-to-continue 0.05 --summary-json-out artifacts\sweep_r8_boundary_end2_v3.json --json-out artifacts\sweep_r8_boundary_end2_v3.json
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --ranks 8 --lrs 2e-4 --families qkv --exclude-end-layers 4 --min-generation-score-to-continue 0.05 --summary-json-out artifacts\sweep_r8_boundary_end4_v3.json --json-out artifacts\sweep_r8_boundary_end4_v3.json
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --ranks 8 --lrs 2e-4 --families qkv --exclude-start-layers 2 --exclude-end-layers 2 --min-generation-score-to-continue 0.05 --summary-json-out artifacts\sweep_r8_boundary_start2_end2_v3.json --json-out artifacts\sweep_r8_boundary_start2_end2_v3.json
```

## Results

| Config | Swapped modules | Adapter params | Best recovery | Best generation score | Held-out token F1 | Held-out recall | Peak MB | Beats NF4 F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qkv`, exclude end 2 | 78 | 1,490,944 | 57.47% | 0.3011 | 0.0927 | 0.1029 | 1703.16 | No |
| `qkv`, exclude end 4 | 72 | 1,376,256 | 52.73% | 0.2091 | 0.0688 | 0.0799 | 1701.99 | No |
| `qkv`, exclude start 2 and end 2 | 72 | 1,376,256 | 77.39% | 0.3220 | 0.1043 | 0.1298 | 1688.96 | No |

Detailed artifacts:

- `artifacts/sweep_r8_boundary_end2_v3.json`
- `artifacts/sweep_r8_boundary_end2_v3_r8_lr2e-4_qkv.json`
- `artifacts/sweep_r8_boundary_end4_v3.json`
- `artifacts/sweep_r8_boundary_end4_v3_r8_lr2e-4_qkv.json`
- `artifacts/sweep_r8_boundary_start2_end2_v3.json`
- `artifacts/sweep_r8_boundary_start2_end2_v3_r8_lr2e-4_qkv.json`

## Conclusion

Boundary isolation is useful for loss recovery, especially preserving both early and late decoder layers. The balanced `exclude-start=2, exclude-end=2` run recovered `77.39%` of the zero-shot regression and had the best held-out generation result in this boundary pass.

It still does not beat NF4 on held-out generation quality. The best boundary run reached token F1 `0.1043`, below the NF4 target `0.1562`, while also using more peak allocated VRAM than the NF4 baseline (`1688.96 MB` vs `967.23 MB`).

The next experiment should not be another blind boundary sweep. The evidence points to changing the adaptation path: either train a stronger packed/ternary adapter objective, compare against the same layer-boundary policy for NF4/8bit baselines, or add a direct generation-quality optimization signal before spending more GPU time on schedule tweaks.
