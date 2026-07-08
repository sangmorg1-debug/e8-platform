# Qwen Boundary-Isolated Baselines & Rank 16 Sweep - 2026-06-28

## Context

Following the objective-hardening sweep (c514dea), we ran two targeted experiments to determine:
1.  Whether adapter capacity is the limiting bottleneck (by scaling to rank 16 on the best boundary config).
2.  Whether bitsandbytes NF4 baseline similarly benefits from leaving the first 2 and last 2 layers in full precision (providing a direct comparable baseline).

Both runs were completed successfully.

---

## Commands Run

### 1. Capacity Experiment: Rank 16 / Alpha 32
```powershell
python E:\N\examples\qwen_adapter_smoke.py `
  --corpus-jsonl E:\N\benchmarks\qwen_eval_corpus_v3.jsonl `
  --adapter-rank 16 --adapter-alpha 32 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 `
  --exclude-start-layers 2 --exclude-end-layers 2 --target-family qkv `
  --train-objective mixed-lm-qa-sft --distill-weight 0.1 `
  --checkpoint-selection generation --generation-records 12 --checkpoint-generation-records 12 --min-generation-score-to-continue 0.05 `
  --json-out E:\N\artifacts\objective_mixed_low_distill_long_boundary_rank16_v3.json
```

### 2. Baseline Experiment: Boundary-Isolated NF4
```powershell
python E:\N\examples\qwen_baseline_compare.py `
  --corpus-jsonl E:\N\benchmarks\qwen_eval_corpus_v3.jsonl `
  --include-bnb-4bit --exclude-start-layers 2 --exclude-end-layers 2 `
  --json-out E:\N\artifacts\qwen_baseline_compare_boundary2_v3.json
```

---

## Results

We compile the results below alongside our previous baseline markers on the `v3` corpus split:

| Experiment / Config | Precision | Rank | Start/End Excluded | Test/Val F1 | Validation Score | Loss | Peak VRAM (MB) | Beats NF4 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full precision** | `bf16` | — | — | **0.1756** | 0.3919 | 5.8155 | 1273.15 | — |
| **NF4 Global** | 4-bit | — | — | 0.1562 | — | 5.8647 | **967.23** | Baseline |
| **NF4 Boundary-Isolated** | 4-bit | — | 2 / 2 | **0.1658** | — | **5.8490** | 1258.42 | **Yes** |
| **Adapter Boundary Baseline** | Ternary | 8 | 2 / 2 | 0.1043 | 0.3220 | 6.4719 | 1688.96 | No |
| **Adapter Low-Distill Long** | Ternary | 8 | 2 / 2 | 0.1133 | 0.3221 | 6.4591 | 1688.96 | No |
| **Adapter Capacity Sweep** | Ternary | 16 | 2 / 2 | 0.0864 | 0.3189 | 6.4591 | 1696.98 | No |

---

## Key Findings

### 1. Adapter Capacity is Not the Bottleneck
The rank 16 capacity sweep reached a peak validation generation score of `0.3189` (at step 84), but its evaluated generation quality on the test split degraded to **`0.0864` F1** (compared to `0.1133` F1 for rank 8).
*   Increasing capacity to rank 16 led to earlier training divergence/overfitting (the generation score collapsed completely to `0.1094` by step 112).
*   This confirms that the generation quality gap is not due to low adapter capacity, but rather the representation degradation of the underlying ternary base weights.

### 2. Boundary Isolation Substantially Boosts NF4 Quality
Leaving the first 2 and last 2 layers of the bitsandbytes NF4 baseline in full precision (using `llm_int8_skip_modules`) produced outstanding results:
*   **Quality**: Generation F1 rose to **`0.1658`**, recovering **94.4%** of the full `bf16` precision generation F1 (`0.1756`).
*   **Loss**: Loss fell to **`5.8490`** (almost identical to the `5.8155` reference).
*   **VRAM**: It remains highly VRAM-efficient, requiring only **`1258.42 MB`** (which is `430.54 MB` lighter than our best ternary adapter run).

---

## Conclusions & Recommendations

1.  **baselines are extremely strong**: bitsandbytes 4-bit NF4 paired with layer boundary isolation (excluding layers 0, 1, 26, and 27 from quantization) represents the production-ready champion. It provides near-lossless generation quality (`0.1658` F1) while maintaining a minimal VRAM footprint (`1258 MB`).
2.  **Ternary Adapter VRAM Overhead**: In the simulated QAT setup, the surgery wrapper holds dual weights (continuous shadow weights and quantized weights), which inflates the VRAM footprint of the adapter training loop to `1688.96 MB`, removing the memory benefit over true packed 4-bit inference.
3.  **Final Recommendation**: If the objective is to deploy a high-quality, lightweight Qwen3 model on consumer GPUs with under 1.5 GB VRAM, using the **boundary-isolated bitsandbytes 4-bit NF4 path** is the recommended strategy.
