# Qwen Recovery Sweep - 2026-06-26

Target: recover more than 70% of the zero-shot ternary loss regression at `lambda=1.0` while staying under a 6GB VRAM budget.

Result: target not met. The best measured run recovered 64.90% at `lambda=1.0` with peak allocated VRAM of 1444.93 MB.

## Best Run

Command:

```powershell
python examples\qwen_vram_smoke.py --mode quality-smoke --dtype bfloat16 --batch-size 2 --seq-len 32 --train-batches 16 --eval-batches 4 --quality-split interleaved --quality-text scratch_inputs.txt --schedule full-ternary --steps 112 --lr 0.0002 --inactive-lr 0 --lambda-start 1 --lambda-end 1 --eval-lambdas 0,0.25,0.5,0.75,1 --json-out artifacts\qwen_quality_bfloat16_scratch_full112_bs2_train16_interleaved_lr2e4.json
```

Metrics:

| Metric | Value |
| --- | ---: |
| Split | interleaved |
| Schedule | full-ternary |
| Steps | 112 |
| LR | 0.0002 |
| Reference loss at lambda=0 | 5.5284 |
| Zero-shot loss at lambda=1 | 15.9590 |
| Trained loss at lambda=1 | 9.1891 |
| Recovery at lambda=1 | 64.90% |
| Peak allocated VRAM | 1444.93 MB |
| Under 6144 MB budget | yes |

## Sweep Summary

| Run | Split | Schedule | Steps | LR | Recovery at lambda=1 | Peak MB | Hit target |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `qwen_quality_bfloat16_scratch_full112_bs2_train16_interleaved_lr2e4.json` | interleaved | full-ternary | 112 | 0.0002 | 64.90% | 1444.93 | no |
| `qwen_quality_bfloat16_scratch_full168_bs2_train16_interleaved_lr2e4.json` | interleaved | full-ternary | 168 | 0.0002 | 63.97% | 1444.93 | no |
| `two_stage112_lr2` | interleaved | two-stage | 112 | 0.0002 | 62.03% | 1444.93 | no |
| `ramp_hold112_lr2` | interleaved | ramp-then-hold | 112 | 0.0002 | 61.32% | 1444.93 | no |
| `qwen_quality_bfloat16_scratch_full112_bs2_train16_interleaved.json` | interleaved | full-ternary | 112 | 0.0001 | 60.14% | 1444.93 | no |
| `cosine112_lr2` | interleaved | cosine | 112 | 0.0002 | 55.45% | 1444.93 | no |
| `cosine28` | edge | cosine | 28 | 0.0001 | 49.18% | 1377.70 | no |
| `two_stage28` | edge | two-stage | 28 | 0.0001 | 47.20% | 1377.70 | no |
| `two_stage56` | edge | two-stage | 56 | 0.0001 | 46.65% | 1377.70 | no |
| `linear28` | edge | linear | 28 | 0.0001 | 45.81% | 1377.10 | no |
| `ramp_hold56` | edge | ramp-then-hold | 56 | 0.0001 | 45.36% | 1377.70 | no |
| `qwen_quality_bfloat16_scratch_full112_bs2_train16.json` | edge | full-ternary | 112 | 0.0001 | 40.94% | 1444.93 | no |

## Interpretation

The VRAM target is not the blocker: every tested recipe stayed under 1.5GB peak allocated memory, far below the 6GB budget.

Quality is the blocker. The best interleaved run improved substantially over the original edge split, but `lambda=1.0` still plateaued below the 70% recovery target. Increasing LR from `0.0001` to `0.0002` helped; `0.0003` destabilized the endpoint. Extending the best LR from 112 to 168 steps did not improve recovery.

The next change should be architectural or objective-level, not another blind schedule sweep. Candidate directions:

1. Add a held-out eval callback/checkpoint selector so recovery is measured through training, not only at the end.
2. Try a scale-aware or per-row ternary scaling variant for Qwen projections.
3. Train only a narrower target subset first, such as MLP projections or attention projections, to identify which swapped module family dominates the `lambda=1.0` loss.
