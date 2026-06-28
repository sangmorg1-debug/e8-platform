# Handoff Plan: Granular Next Steps for Qwen Ternary Adaptation (2026-06-28)

This document outlines the granular implementation plan for the next five development phases of the Neuro-Symbolic Qwen adaptation project. These phases are designed to resolve the generation-quality gap between ternary models and standard quantization baselines (like boundary-isolated 4-bit NF4).

---

## Guidelines & General Cautions

1.  **Commit Incremental Progress**: Commit and verify after completing each phase. Do not build all five phases in one pass; maintaining clean rollback points prevents large, tangled diffs.
2.  **No Full GPU Sweeps Early**: For each phase, run unit/regression tests and a tiny 5-step smoke test before dedicating full GPU run time.
3.  **Preserve Baselines**: Never break or alter existing baseline paths (e.g., standard LoRA, default quantization behaviors) when implementing new optional features (like DoRA or HGF).

---

## Phase 1: Robust Generation Metrics

### Goal
Implement comprehensive generation and semantic metrics to prevent optimizing against a small, fragile token overlap F1 score.

### Detailed Design
*   **Repetition Metrics**: Add calculation of token loop patterns and n-gram repetitions (e.g., measuring 1-gram, 2-gram, and 3-gram repeat rates in generated text). Expose these inside the evaluation reports.
*   **Optional Semantic Similarity**: Integrate an optional semantic comparison (using `BERTScore` or a lightweight `sentence-transformers` model). 
*   **Soft Dependency Guard**: Wrap semantic imports in a try-except block so the evaluation run falls back to lexical F1 cleanly (with a warning) if optional libraries are missing:
    ```python
    try:
        from sentence_transformers import SentenceTransformer
        HAS_SEMANTIC_METRICS = True
    except ImportError:
        HAS_SEMANTIC_METRICS = False
    ```
*   **Comparable Baselines**: Ensure that baseline evaluation scripts (`examples/qwen_baseline_compare.py`) compute and save these same repetition and semantic metrics for `Full BF16` and `NF4` models.

### Definition of Success
Every generation report JSON includes repetition metrics and semantic similarity scores (if dependencies are present), and the baseline compare command runs successfully without crashing.

---

## Phase 2: Optional DoRA (Weight-Decomposed Low-Rank Adaptation)

### Goal
Directly address the magnitude loss caused by ternary quantization by implementing weight-decomposed directional updates.

### Detailed Design
*   **Optional Parameterization**: Add a `--use-dora` flag to `examples/qwen_adapter_smoke.py`. Keep DoRA default-off to preserve standard LoRA baseline behavior.
*   **Decomposition Implementation**: In `LowRankAdapter` (`neuro_symbolic/qwen_surgery.py`), decompose the weight update:
    $$W = W_{quant} + \Delta W$$
    Where $\Delta W$ is decomposed into a magnitude parameter $m$ and a directional update using low-rank matrices $A$ and $B$, following the DoRA formulation.
*   **Serialization & Deserialization**: Verify that both `save_adapter_state` and `load_adapter_state` correctly handle the extra magnitude parameter without shape mismatches.

### Definition of Success
The DoRA save/reload validation checks return a loss difference of zero (or float precision limit), and the legacy LoRA execution remains fully functional.

---

## Phase 3: Quantization Warmup & RMSNorm Calibration

### Goal
Prevent catastrophic initial degradation by introducing a gentle quantization schedule and flexible normalization controls.

### Detailed Design
*   **Schedule Visibility**: Record and output the exact dynamic lambda blending schedule ($\lambda_t$) in the run log and the final JSON report.
*   **Flexible RMSNorm**: Expose an option to toggle pre-projection RMSNorm on/off during model surgery or surgery evaluation:
    ```powershell
    python examples/qwen_adapter_smoke.py --apply-rmsnorm False ...
    ```

### Definition of Success
The lambda schedule is fully audited in the training JSON reports, and RMSNorm configurations can be toggled without causing parameter shape or model-loading failures.

---

## Phase 4: Hybrid Gate Fine-Tuning (HGF)

### Goal
Provide higher-precision adaptation to critical gating projections to stabilize routing in SwiGLU MLP layers.

### Detailed Design
*   **Gating Precision**: Implement an option where critical gate projections (e.g., `gate_proj`) receive dedicated full-precision shadow adapters, or are excluded from quantization while other MLP weights are ternary.
*   **Safe Gate Initialization**: Ensure gate parameters are initialized such that the adapter outputs default to zero initially, preserving the starting model's representation.

### Definition of Success
HGF mode loads and compiles successfully, and runs on a 5-step smoke test without regressing against the plain DoRA/LoRA baselines.

---

## Phase 5: Directional Activation Correction (DAC)

### Goal
Measure and correct systematic activation bias shifts introduced by ternary quantization.

### Detailed Design
*   **Activation Shift Measurement**: Write a diagnostics script that measures the shift in mean activation vectors between the full-precision layers and their quantized ternary counterparts. Output an `activation_shift_report.json`.
*   **Correction Module Wrapper**: Since Qwen's RMSNorm layers do not expose a bias parameter, wrap the outputs of `BitLinear` layers with a correction module that adds a trainable/calibrated bias vector to offset the shift:
    ```python
    class BiasCorrectionWrapper(nn.Module):
        def __init__(self, linear_layer, dim):
            super().__init__()
            self.layer = linear_layer
            self.bias = nn.Parameter(torch.zeros(dim))
        def forward(self, x):
            return self.layer(x) + self.bias
    ```

### Definition of Success
The diagnostics script successfully outputs an activation shift report, and the correction module wrapper compiles and runs in the QAT loop.
