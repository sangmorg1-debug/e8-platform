# Qwen Distillation Objective - 2026-06-26

Target: improve full all-projection `lambda=1.0` recovery above 70% under the 6144 MB VRAM budget by adding an online distillation objective.

Result: target still not met. Token-mean distillation improved the full all-projection run over the previous CE-only best, but the best measured recovery was 67.36%.

## What Changed

`examples/qwen_vram_smoke.py` now supports online lambda-0 self-distillation:

- `--distill-weight`
- `--distill-temperature`

For each training batch with `distill_weight > 0`:

1. Set all `BitLinear` modules to `lambda=0`.
2. Run a no-grad teacher forward pass with the current continuous latent weights.
3. Restore the scheduled lambda.
4. Train on `cross_entropy + distill_weight * KL(student_logits, teacher_logits)`.

This avoids loading a second Qwen model, so the memory profile remains close to the CE-only run.

## Objective Scaling Fix

The first diagnostic run used `torch.nn.functional.kl_div(..., reduction="batchmean")` directly on `[batch, seq, vocab]` logits. For sequence logits, `batchmean` divides by batch size but still sums over the sequence dimension, which made the KL term scale with `seq_len`.

The committed implementation uses token-mean KL instead:

```python
per_token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
loss = per_token_kl.mean() * (temperature**2)
```

This keeps the distillation loss on the same rough scale when sequence length changes.

## Corrected Sweep

Artifact:

`artifacts/qwen_distill_tokenmean_bfloat16_scratch_all_full112_interleaved_lr2e4_t2_bestckpt.json`

Common settings:

- Model: `Qwen/Qwen3-0.6B`
- Device: `cuda:0`
- Dtype: `bfloat16`
- Target family: `all`
- Scaling: `mean`
- Schedule: `full-ternary`
- Steps: `112`
- LR: `0.0002`
- Inactive LR: `0`
- Batch size: `2`
- Seq len: `32`
- Train batches: `16`
- Eval batches: `4`
- Split: `interleaved`
- Eval checkpoint interval: `28`
- Restore best checkpoint: `yes`
- Distillation temperature: `2`

| Run | Distill weight | Lambda=1 loss | Recovery | Peak MB | Hit 70% |
| --- | ---: | ---: | ---: | ---: | --- |
| Previous CE-only best | 0 | 9.1891 | 64.90% | 1444.9 | no |
| `all_tokenmean_distill2` | 2 | 8.9910 | 66.80% | 1463.5 | no |
| `all_tokenmean_distill4` | 4 | 9.3897 | 62.98% | 1463.5 | no |
| `all_tokenmean_distill8` | 8 | 8.9334 | 67.36% | 1463.5 | no |

## Interpretation

Online lambda-0 distillation is a real improvement over CE-only training for the full all-projection target, but it is not enough to clear 70% recovery in this setup.

The memory result is good: the added teacher forward kept peak allocated VRAM at 1463.5 MB, still far below the 6144 MB target.

The quality result narrows the next step. Since broad all-projection distillation still plateaus below 70%, the next useful experiment should isolate the MLP projections more finely:

1. Add target families for `gate_proj`, `up_proj`, and `down_proj`.
2. Measure each MLP projection family alone.
3. Try hybrid targets that keep the worst MLP projection continuous while ternarizing attention plus the less harmful MLP projections.

## Verification

```powershell
python -m pytest tests\ -q
python -m py_compile examples\qwen_vram_smoke.py
```

Verification result after implementation and the corrected sweep:

- `73 passed, 1 warning`
- Compile check passed
