# Qwen Hybrid Target Search - 2026-06-26

Goal: find the best Qwen3-0.6B ternary target under the 6144 MB VRAM budget, then prove the selected hybrid survives pack/save/reload.

## Result

Best current recipe:

- Target family: `attention_gate`
- Target modules: `gate_proj`, `k_proj`, `o_proj`, `q_proj`, `v_proj`
- Left full precision: `up_proj`, `down_proj`, embeddings, norms, `lm_head`
- Scaling: `mean`
- Schedule: `full-ternary`
- Steps: `112`
- LR: `0.0002`
- Inactive LR: `0`
- Objective: CE + cached lambda-0 distillation
- Distill weight: `2`
- Distill temperature: `2`
- Eval split: interleaved held-out windows from `scratch_inputs.txt`

Best measured lambda=1 recovery: `76.18%`, with peak allocated VRAM `1433.3 MB`.

## Fine MLP And Hybrid Ablation

Artifact:

`artifacts/qwen_mlp_fine_hybrid_bfloat16_scratch_full112_interleaved_lr2e4_bestckpt.json`

| Run | Target family | Lambda=1 loss | Recovery | Peak MB | Hit 70% |
| --- | --- | ---: | ---: | ---: | --- |
| `attention_gate_full112` | `attention_gate` | 7.7891 | 71.80% | 1396.2 | yes |
| `gate_full112` | `gate` | 6.4109 | 70.47% | 1383.5 | yes |
| `attention_down_full112` | `attention_down` | 9.4299 | 67.01% | 1403.2 | no |
| `attention_up_full112` | `attention_up` | 8.2337 | 66.50% | 1396.2 | no |
| `down_full112` | `down` | 9.3918 | 55.64% | 1389.7 | no |
| `up_full112` | `up` | 6.7210 | 52.64% | 1383.1 | no |

Interpretation: `up_proj` and `down_proj` are the damaging MLP projections. `gate_proj` is the only MLP projection that can be added to attention while still clearing 70% in this setup.

## Longer Narrower Proof

Artifact:

`artifacts/qwen_attention_gate_bfloat16_scratch_full168_interleaved_lr2e4_bestckpt.json`

`attention_gate` with 168 steps did not improve the best checkpoint. Eval recovery peaked early, then regressed:

| Step | Eval loss | Recovery |
| ---: | ---: | ---: |
| 28 | 8.1307 | 67.54% |
| 56 | 7.7891 | 71.80% |
| 84 | 7.8596 | 70.92% |
| 112 | 7.9317 | 70.02% |
| 140 | 7.9670 | 69.58% |
| 168 | 8.1133 | 67.76% |

Interpretation: longer training lowered training loss but hurt held-out eval after step 56. Eval checkpoint selection is required; "just train longer" is not the next quality lever.

## Cached Teacher Distillation

Artifact:

`artifacts/qwen_attention_gate_cached_distill_bfloat16_scratch_full112_interleaved_lr2e4_t2_bestckpt.json`

The training script now supports `--distill-teacher-mode cached-lambda0`, which captures lambda-0 teacher logits once before training. This avoids a moving teacher and avoids loading a second Qwen model.

| Run | Distill weight | Lambda=1 loss | Recovery | Peak MB | Hit 70% |
| --- | ---: | ---: | ---: | ---: | --- |
| `attention_gate_cached_distill2` | 2 | 7.4379 | 76.18% | 1433.3 | yes |
| `attention_gate_cached_distill4` | 4 | 7.5426 | 74.88% | 1434.2 | yes |
| `attention_gate_cached_distill8` | 8 | 7.6017 | 74.14% | 1434.2 | yes |

Interpretation: cached lambda-0 distillation is useful, but more weight is not better. Weight 2 is the current best.

## Pack/Reload Proof

Artifact:

`artifacts/qwen_attention_gate_cached_distill_pack_smoke_projection_only.json`

Packed binary output:

`artifacts/qwen_attention_gate_projection_only_packed.pt`

The `.pt` file is intentionally ignored by git. Regenerate it with:

```powershell
python examples\qwen_hybrid_pack_smoke.py --quality-text scratch_inputs.txt --json-out artifacts\qwen_attention_gate_cached_distill_pack_smoke_projection_only.json --pack-out artifacts\qwen_attention_gate_projection_only_packed.pt --max-loss-delta 0.05
```

Projection-only pack/reload disables E8 embedding quantization, so the proof isolates whether packed BitLinear projections preserve the selected hybrid.

| Metric | Value |
| --- | ---: |
| Source packed lambda=1 loss | 7.4379 |
| Reloaded packed lambda=1 loss | 7.4463 |
| Absolute loss delta | 0.008423 |
| Tolerance | 0.05 |
| Equivalent | yes |
| Source peak MB | 1933.1 |
| Reload peak MB | 2426.5 |

This proof exposed and fixed a real Triton bug: packed bfloat16 inference failed because unpacked weights were fp32 while activations were bf16 at `tl.dot`. The packed ternary and packed 2-bit kernels now cast activation tiles to fp32 at the dot boundary.

## Current Best Next Step

Use `attention_gate + cached-lambda0 distill_weight=2` as the baseline for the next real data run. The next improvement should not be another broad target sweep; the useful options are:

1. Run the same recipe on more held-out text to see whether 76.18% holds.
2. Add a small validation corpus with different writing style before tuning further.
3. Test whether E8 embedding quantization can be added after projection-only pack equivalence without exceeding the loss budget.
