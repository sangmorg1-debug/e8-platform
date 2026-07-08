# Qwen Architecture Ablation - 2026-06-26

Target: improve `lambda=1.0` recovery past 70% under the 6144 MB VRAM budget by changing architecture/objective-level mechanics instead of running more blind schedule sweeps.

Result: target still not met. The new tooling is useful, but the measurements point to the MLP/all-projection ternary swap as the hard case. VRAM remains comfortably below budget.

## What Changed

1. Eval checkpoint selection:
   - `examples/qwen_vram_smoke.py` now supports `--eval-checkpoint-every N`.
   - `--restore-best-checkpoint` snapshots BitLinear weights and biases when held-out eval recovery improves, then restores the best checkpoint before final reporting.
   - Sweep recipes can set `eval_checkpoint_every` and `restore_best_checkpoint`.

2. Scale-aware ternary variants:
   - `BitLinear` now supports `mean`, `median`, `row-mean`, and `row-median` scaling.
   - `row-mean` and `row-median` keep one gamma per output row.
   - `examples/qwen_vram_smoke.py` exposes this with `--scaling-mode`.

3. Target-family ablations:
   - `examples/qwen_vram_smoke.py` now supports `--target-family all|attention|mlp|qkv|output`.
   - The target families delegate to the existing Qwen surgery API rather than adding a second swap implementation.

## Proof Artifacts

| Artifact | Purpose |
| --- | --- |
| `artifacts/qwen_quality_bfloat16_scratch_rowmean_all_full112_bs2_train16_interleaved_lr2e4_bestckpt.json` | Full all-projection row-mean scaling plus eval checkpoint restore |
| `artifacts/qwen_ablation_bfloat16_scratch_attention_mlp_full112_interleaved_lr2e4_bestckpt.json` | Attention-only vs MLP-only ablation |
| `artifacts/qwen_ablation_bfloat16_scratch_qkv_output_full112_interleaved_lr2e4_bestckpt.json` | QKV-only vs output-projection-only ablation |

## Results

All runs used:

- Model: `Qwen/Qwen3-0.6B`
- Device: `cuda:0`
- Dtype: `bfloat16`
- Batch size: `2`
- Seq len: `32`
- Train batches: `16`
- Eval batches: `4`
- Split: `interleaved`
- Schedule: `full-ternary`
- Steps: `112`
- LR: `0.0002`
- Inactive LR: `0`
- Eval checkpoint interval: `28`
- Restore best checkpoint: `yes`

| Run | Target family | Scaling | Swapped modules | Trainable params | Reference loss | Zero-shot loss | Best/restored lambda=1 loss | Recovery | Best step | Peak MB | Hit 70% |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Previous best full run | all | mean | 196 | 440,401,920 | 5.5284 | 15.9590 | 9.1891 | 64.90% | end-only | 1444.9 | no |
| Row-mean full run | all | row-mean | 196 | 440,401,920 | 5.5284 | 15.5968 | 9.3594 | 61.95% | 56 | 1444.9 | no |
| Attention-only | attention | mean | 112 | 176,160,768 | 5.5284 | 13.3341 | 8.1344 | 66.61% | 112 | 1392.7 | no |
| MLP-only | mlp | mean | 84 | 264,241,152 | 5.5284 | 15.6514 | 9.9972 | 55.85% | 56 | 1404.7 | no |
| QKV-only | qkv | mean | 84 | 117,440,512 | 5.5284 | 8.9193 | 7.1163 | 53.17% | 84 | 1385.7 | no |
| Output-only | output | mean | 28 | 58,720,256 | 5.5284 | 7.9576 | 6.9765 | 40.39% | 56 | 1387.6 | no |

## Interpretation

Eval checkpoint selection works and prevents late-step degradation from being hidden. It helped pick earlier checkpoints for row-mean full, MLP-only, QKV-only, and output-only runs. It did not create a 70% recovery result.

Per-row scaling did not improve the full all-projection target. The row-mean all-projection run reduced the zero-shot loss slightly versus the previous mean-scaling run, but final restored recovery dropped from 64.90% to 61.95%. This is a negative result for row-mean as a simple fix.

The ablation points at MLP/full compression as the main quality problem:

- MLP-only zero-shot loss was nearly as bad as full all-projection zero-shot loss.
- MLP-only recovery was much lower than attention-only recovery.
- Attention-only was the best new architecture run at 66.61%, but it is not equivalent to the full all-projection compression target because MLP projections stayed full precision.
- QKV-only and output-only have lower absolute losses because they swap fewer parameters, but their recovery fractions are lower.

The next step should not be another LR/schedule sweep. The evidence now argues for one of these objective or architecture changes:

1. Hybrid compression: keep MLP projections continuous or less aggressively quantized while packing attention first.
2. MLP-specific objective: add distillation/logit matching against the `lambda=0` model while training MLP BitLinear layers.
3. MLP-specific scaling: try group-wise or channel-wise scaling inside MLP projections, not just row-wise scaling across every target family.

## Verification

```powershell
python -m pytest tests\ -q
python -m py_compile examples\qwen_vram_smoke.py neuro_symbolic\quantization.py
```

Verification result:

- `71 passed, 1 warning`
- Compile check passed

