# Qwen Objective Hardening on Boundary Config - 2026-06-27

## Context

This pass followed the boundary-isolation result recorded in:

- `docs/qwen_boundary_isolation_sweep_2026-06-27.md`
- `artifacts/sweep_r8_boundary_start2_end2_v3.json`

The best boundary config before this pass was:

- Target family: `qkv`
- Boundary policy: `--exclude-start-layers 2 --exclude-end-layers 2`
- Rank: `8`
- Adapter alpha: `16`
- LR: `2e-4`
- Objective: `mixed-lm-qa-sft`
- Distill weight: `0.5`
- Steps: `56`
- Test-split token F1: `0.1043`
- Validation generation selection score: `0.3220`
- Recovery: `77.39%`
- Peak allocated VRAM: `1688.96 MB`

The NF4 v3 target remains:

- Test-split token F1: `0.1562`
- Peak allocated VRAM: `967.23 MB`

## Important Comparability Note

Direct `qwen_adapter_smoke.py` runs default to `--adapter-alpha 8.0`. The rank-sweep baseline uses `adapter_alpha = rank * 2`, so rank 8 uses alpha 16.

Two exploratory alpha-8 runs were discarded from the committed evidence. The committed runs below include `--adapter-alpha 16` so they are comparable to the boundary baseline.

## Commands

Pure answer-only QA-SFT, no distillation:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 1e-4 --steps 56 --exclude-start-layers 2 --exclude-end-layers 2 --target-family qkv --train-objective qa-sft --distill-weight 0.0 --checkpoint-selection generation --generation-records 12 --checkpoint-generation-records 12 --min-generation-score-to-continue 0.05 --json-out artifacts\objective_qa_sft_no_distill_boundary_alpha16_v3.json
```

Longer lower-LR mixed objective with reduced distillation:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family qkv --train-objective mixed-lm-qa-sft --distill-weight 0.1 --checkpoint-selection generation --generation-records 12 --checkpoint-generation-records 12 --min-generation-score-to-continue 0.05 --json-out artifacts\objective_mixed_low_distill_long_boundary_alpha16_v3.json
```

## Results

| Config | Objective | LR | Steps | Distill | Test F1 | Test Recall | Validation F1 | Validation Score | Recovery | Peak MB | Beats NF4 F1 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Boundary baseline | `mixed-lm-qa-sft` | `2e-4` | 56 | 0.5 | 0.1043 | 0.1298 | 0.1456 | 0.3220 | 77.39% | 1688.96 | No |
| Pure QA-SFT | `qa-sft` | `1e-4` | 56 | 0.0 | 0.1005 | 0.1190 | 0.1234 | 0.2583 | 46.71% | 1611.15 | No |
| Low-distill long mixed | `mixed-lm-qa-sft` | `5e-5` | 112 | 0.1 | 0.1133 | 0.1384 | 0.1435 | 0.3221 | 54.65% | 1688.96 | No |

Detailed artifacts:

- `artifacts/objective_qa_sft_no_distill_boundary_alpha16_v3.json`
- `artifacts/objective_mixed_low_distill_long_boundary_alpha16_v3.json`

## Interpretation

Pure answer-only QA-SFT did not help. It reduced peak VRAM slightly, but test generation F1 fell below the boundary baseline and validation generation score also dropped.

The longer lower-LR mixed objective with reduced distillation is a real improvement on test-split generation quality: `0.1133` vs the boundary baseline `0.1043`. It did this without increasing peak allocated VRAM.

That improvement is still not enough. It remains below the NF4 target `0.1562`, and its VRAM is still higher than the NF4 baseline.

## Next Step

The best evidence-backed direction is no longer pure objective tuning alone. The next experiment should combine the improved low-distill setting with a stronger adaptation path, for example:

- Add save/reload proof for the current best low-distill run.
- Run a narrow `rank=16`, alpha 32 version of the same low-distill setting to test whether adapter capacity, not objective, is the limiting factor.
- Compare the same boundary policy against NF4/8bit if the baseline tool can isolate boundary layers, otherwise document that global bitsandbytes is the only currently available baseline.

Do not claim real-world quality yet. The model still trails NF4 on held-out generation quality.
