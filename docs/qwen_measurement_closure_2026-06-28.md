# Qwen Measurement Closure

## Purpose

Close the current Qwen3-0.6B experiment loop with one ordered pass:

1. Lock the best evidence-backed ternary configuration.
2. Run a longer held-out generation-quality experiment.
3. Prove save/reload and pack/reload persistence.
4. Compare against full precision and standard quantization baselines.
5. Decide what the evidence says to do next.

The main question was whether the Project N ternary/hybrid path is now close to
a practical real-world model-quality claim, not just a mechanical compression
claim.

## Locked Configuration

The evidence-backed ternary adapter baseline is:

- Model: `Qwen/Qwen3-0.6B`
- Corpus: `benchmarks/qwen_eval_corpus_v3.jsonl`
- Target family: `qkv`
- Boundary policy: leave first 2 and last 2 decoder layers full precision
- Adapter: rank 8, alpha 16
- LR: `5e-5`
- Objective: `mixed-lm-qa-sft`
- Mixed QA ratio: `0.67`
- Distillation: cached lambda-0 teacher, weight `0.1`, temperature `2`, token mode `context`
- Checkpointing: validation generation selection every 28 steps
- Final generation check: all 12 prompt-style test records in v3

This supersedes the earlier `attention_gate + distill_weight=2` working
baseline for this measurement pass. The later boundary sweeps showed `qkv`
with low-distill mixed objective was the strongest ternary adapter result on
held-out test F1.

## Longer Adapter Run

Command:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 168 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family qkv --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --generation-split test --generation-records 12 --checkpoint-generation-records 12 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --adapter-save-out artifacts\best_qkv_boundary_alpha16_v3_168.pt --json-out artifacts\objective_mixed_low_distill_168_boundary_alpha16_v3_save_reload.json
```

Result:

| Run | Steps | Best Validation Step | Validation Selection Score | Test F1 | Test Recall | Eval Loss | Peak MB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prior best adapter | 112 | 84 | 0.3221 | **0.1133** | **0.1384** | 6.4726 | 1688.96 |
| Longer adapter | 168 | 140 | **0.3739** | 0.0825 | 0.0963 | 6.7383 | 2492.63 |

Adapter persistence:

| Artifact | Adapter Count | Reload Delta |
|---|---:|---:|
| `artifacts\best_qkv_boundary_alpha16_v3_168.pt` | 72 | 0.000000 |

Interpretation:

The longer run is not a win. It improved validation generation selection but
hurt test-split generation quality. That points to overfitting, validation/test
mismatch, or too-small held-out prompt coverage. The 112-step adapter result
remains the best ternary adapter result by test F1.

## Boundary-Aware Pack/Reload

The pack smoke was updated so `qwen_hybrid_pack_smoke.py` and
`prepare_qwen_for_block_cycling()` accept and pass through boundary exclusions.
This was required because the low-level packer already supported boundary
metadata, but the higher-level proof command could not previously generate a
boundary-isolated packed artifact.

Command:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --target-family qkv --exclude-start-layers 2 --exclude-end-layers 2 --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --steps 112 --lr 5e-5 --inactive-lr 0 --eval-checkpoint-every 28 --restore-best-checkpoint --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 12 --generation-split test --generation-records 12 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --pack-out artifacts\qwen_qkv_boundary2_projection_only_packed.pt --json-out artifacts\qwen_qkv_boundary2_projection_pack_reload_v3.json
```

Result:

| Metric | Value |
|---|---:|
| Loss equivalent | true |
| Pack/reload loss delta | 0.018060 |
| Source loss | 7.4912 |
| Reloaded loss | 7.5093 |
| Reloaded test F1 | 0.0586 |
| Reloaded test recall | 0.0705 |
| Source peak MB | 2158.07 |
| Reload peak MB | 2370.07 |
| Packed artifact size | about 969 MB |

Interpretation:

Pack/reload works mechanically with boundary metadata. The packed projection
artifact reloads under the 6GB target and does not introduce a large additional
loss delta. It is not quality-competitive yet.

## Baseline Comparison

Command:

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl --eval-split validation --generation-split test --generation-records 12 --max-new-tokens 32 --exclude-start-layers 2 --exclude-end-layers 2 --include-bitsandbytes-8bit --include-bnb-4bit --json-out artifacts\qwen_baseline_compare_boundary2_test_v3.json
```

Result:

| Model Path | Loss | Test F1 | Test Recall | Exact | Peak MB |
|---|---:|---:|---:|---:|---:|
| Full bfloat16 | 5.8155 | **0.1822** | **0.2387** | 0.0000 | 1273.15 |
| bitsandbytes 8-bit | 5.8205 | 0.1696 | 0.2223 | 0.0000 | 1847.28 |
| boundary NF4 4-bit | 5.8490 | 0.1228 | 0.1587 | 0.0000 | **1258.42** |
| best ternary adapter, prior 112-step | 6.4726 | 0.1133 | 0.1384 | 0.0000 | 1688.96 |
| longer ternary adapter, 168-step | 6.7383 | 0.0825 | 0.0963 | 0.0000 | 2492.63 |
| packed qkv ternary projection reload | 7.5093 | 0.0586 | 0.0705 | 0.0000 | 2370.07 |

## Decision

Project N can currently claim:

- Qwen layer surgery works.
- Boundary-isolated training and packing paths work.
- Adapter save/reload works with zero measured reload loss delta.
- Packed projection save/reload works with a small measured loss delta.
- All measured paths stay under the 6GB consumer-GPU target.

Project N should not yet claim:

- Real-world model quality.
- Competitive quality versus standard quantization.
- That longer training alone closes the quality gap.

The strongest practical path in this measurement pass is still standard
boundary NF4 for deployment quality and memory. The best Project N ternary
adapter path is mechanically promising, but it trails boundary NF4 on held-out
test F1 and uses more peak VRAM in the current training/proof harness.

## Next Technical Direction

Stop broad schedule sweeps for now. The evidence says the bottleneck is not
simply step count or rank.

Recommended next work:

1. Build a larger and less self-similar held-out generation set. Twelve test
   prompts are useful for smoke proof, but too small to steer model decisions.
2. Add a direct LoRA-on-packed or adapter-on-packed path so the trainable
   adaptation target matches the eventual packed inference target.
3. Add a side-by-side artifact-size and tokens/sec comparison for full BF16,
   8-bit, NF4, adapter ternary, and packed ternary.
4. Investigate selective full-precision adapters or partial FP residuals before
   another ternary-only objective sweep.
5. Keep NF4 as the baseline to beat, not just full BF16.
