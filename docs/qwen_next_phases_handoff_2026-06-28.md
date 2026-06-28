# Handoff Plan: Granular Next Steps for Qwen Ternary Adaptation (2026-06-28)

This document serves as the master implementation plan and handoff prompt for the next stage of Project N. The goal is to bridge the **0.0573 F1 generation quality deficit** between our current ternary adapter baseline (`0.1680` F1) and the boundary-isolated 4-bit NormalFloat (NF4) champion (`0.2253` F1), under a hard **6GB VRAM constraint**.

---

## 1. Context & Theoretical Foundation

Ternary quantization collapses weights to $\{-1, 0, 1\}$, inducing **deadzone trapping** under the Straight-Through Estimator (STE) and **semantic stiffness** due to the lack of continuous magnitude variance. Extending training steps on a basic LoRA setup merely subjects trapped parameters to gradient noise. 

To break this quality ceiling, we will implement a hybrid error-correction paradigm based on recent literature (2024–2026):
1.  **Weight Decomposition (DoRA)**: Decouples magnitude and direction, absorbing quantization noise into full-precision magnitude vectors.
2.  **Hybrid Gated Flow (HGF)**: Combines a ternary backbone with a gated FP16 LoRA stream to selectively compensate for quantization noise.
3.  **t-SignSGD**: Employs learning-rate-free signed gradient updates with percentile-based gradient filtering to avoid gradient jitter on discrete weights.
4.  **D2Quant (DSQ & DAC)**: Asymmetrically scales MLP activations to prevent SwiGLU outlier truncation, and corrects LayerNorm biases to offset deterministic attention mean shifts.

---

## 2. Incremental Execution Workflow

To avoid a single tangled diff, follow these strict execution rules:
*   **One Phase at a Time**: Commit to Git after completing each phase before starting the next.
*   **Smoke Checks First**: Run the complete unit test suite and a 5-step smoke test (`examples/qwen_finetune.py` / `examples/qwen_adapter_smoke.py`) to verify stability before conducting any long GPU sweep.

```mermaid
graph TD
    P1[Phase 1: Metrics] -->|Commit & Test| P2[Phase 2: DoRA]
    P2 -->|Commit & Test| P3[Phase 3: Warmup]
    P3 -->|Commit & Test| P4[Phase 4: HGF]
    P4 -->|Commit & Test| P5[Phase 5: D2Quant]
```

---

## 3. Phase-by-Phase Technical Specifications

### Phase 1: Diagnostic Metrics & Grounding

#### Goal
Implement comprehensive generation and semantic metrics to prevent optimizing against a fragile, token-overlap F1 score, and establish baseline comparable metrics for BF16/NF4.

#### Detailed Design
1.  **Repetition Metrics**: Add n-gram repetition counters (1-gram, 2-gram, 3-gram repeat rates) to the generation evaluation output to detect degenerative loops.
2.  **Optional Semantic Metrics**: Integrate `BERTScore` or a lightweight `sentence-transformers` similarity scorer. Wrap the import in a soft guard to prevent crashing if dependencies are missing:
    ```python
    try:
        from sentence_transformers import SentenceTransformer
        HAS_SEMANTIC_METRICS = True
    except ImportError:
        HAS_SEMANTIC_METRICS = False
    ```
3.  **Baseline Computations**: Update `examples/qwen_baseline_compare.py` to evaluate and write these new repetition and semantic metrics for `Full BF16` and `NF4` configurations, ensuring baseline comparability.

#### Success Criteria
Every evaluation output JSON contains repetition metrics, semantic similarity fields (when dependencies are installed), and runs cleanly on both baseline models (BF16, NF4) and ternary/adapter models.

---

### Phase 2: Optional DoRA (Weight-Decomposed Low-Rank Adaptation)

#### Goal
Decouple magnitude and direction by implementing QDoRA over ternary BitLinear layers, using continuous magnitude vectors to absorb quantization noise.

#### Detailed Design
1.  **Parameterization**: Add a `--use-dora` flag (defaulting to `False` to protect the existing LoRA baseline).
2.  **Mathematical Update**:
    For each target projection matrix $W_0$ (where $W_0 = W_{quant}$ is frozen ternary), express the forward weight as:
    $$W = m \cdot \frac{W_{quant} + \Delta W}{||W_{quant} + \Delta W||_c}$$
    Where $m \in \mathbb{R}^{d_{out}}$ is a trainable, full-precision magnitude vector (initialized to the column-wise norm of the pre-trained weight $W_0$), and $\Delta W = B \cdot A$ is the low-rank directional update.
3.  **Surgery Integration**: Update `LowRankAdapter` in `neuro_symbolic/qwen_surgery.py` to support this weight-decomposition forward pass.
4.  **Save/Reload Proof**: Update `save_adapter_state` and `load_adapter_state` to serialize/deserialize the magnitude vector $m$ alongside the adapter weights $A$ and $B$.

#### Success Criteria
DoRA save/reload runs show an evaluated loss difference of zero (or float precision limit), and the legacy LoRA path continues to run without modification.

---

### Phase 3: Quantization Warmup & RMSNorm Calibration

#### Goal
Address initial quantization shock through dynamic schedule auditing and configurable pre-projection normalization.

#### Detailed Design
1.  **Warmup Schedule Logging**: Ensure the dynamic lambda schedule ($\lambda_t: 0 \to 1$) used during the warmup phase is explicitly recorded at each checkpoint in the output JSON.
2.  **RMSNorm Toggling**: Add a `--apply-rmsnorm` parameter to `examples/qwen_adapter_smoke.py` (defaulting to `True` for from-scratch, `False` for grafting) to allow selective disabling of internal BitLinear RMSNorm, matching the surgery configuration.

#### Success Criteria
The lambda schedule is fully audited in the training JSON reports, and RMSNorm configurations can be toggled without causing parameter shape or model-loading failures.

---

### Phase 4: Hybrid Gated Flow (HGF)

#### Goal
Implement a gated FP16 LoRA path alongside the ternary backbone to selectively compensate for quantization error in a low-rank subspace.

#### Detailed Design
1.  **HGF Gating**: Instead of direct additive LoRA output:
    $$y = W_{quant} x + \text{LoRA}(x)$$
    Implement a learnable gate $g \in \mathbb{R}$ controlling the low-rank output stream:
    $$y = W_{quant} x + \sigma(g) \cdot \text{LoRA}(x)$$
    Where $\sigma$ is an activation function (e.g., sigmoid or scaled tanh) and $g$ is initialized such that $\sigma(g) = 0$ at step zero (preventing initial quantization shock).
2.  **Gate Schedule**: Implement a three-stage scheduler for $g$:
    *   *Warmup*: $g$ is unfrozen and learns freely.
    *   *Regularization*: Apply L2 decay or clipping to prevent the gate from bypassing the ternary backbone.
    *   *Frozen*: Freeze $g$ to constant scaling factors during the final validation checkpoints.

#### Success Criteria
HGF mode compiles, loads, and executes in a 5-step smoke test, yielding identical outputs to the baseline ternary model at step zero.

---

### Phase 5: D2Quant (DSQ & DAC)

#### Goal
Implement asymmetric scaling on MLP down-projections (DSQ) and apply mean-shift corrections to attention outputs (DAC) to stabilize the forward activation flow.

#### Detailed Design
1.  **Dual-Scale Quantization (DSQ)**:
    Insert an intermediate scaling matrix $S$ between SwiGLU MLP layers:
    $$x_{inter} = \text{SwiGLU}(x W_{up}) \cdot S$$
    $$y = x_{inter} \cdot S^{-1} W_{down}$$
    Compute $S$ dynamically per-channel based on activation distributions to smooth the inputs before down-projection quantization.
2.  **Deviation-Aware Correction (DAC)**:
    Write a calibration script that measures the systematic mean shift $\mu \in \mathbb{R}^{d}$ introduced in activations after attention layers when comparing BF16 vs Ternary. Subtract this constant bias vector from the subsequent LayerNorm biases to anchor activation distributions.

#### Success Criteria
The calibration script outputs a valid `activation_shift_report.json` with computed mean biases, and the correction module successfully shifts LayerNorm bias parameters during forward passes.

---

## 4. Techniques to Avoid for Now

*   **Full-Parameter QAT**: Avoid maintaining full-precision shadow weights and calculating dense gradients for all 0.6B parameters. This violates the 6GB VRAM limit.
*   **Sub-1-bit Binarization**: Avoid binarization schemes (under 1.25 bits) as they suffer from catastrophic information loss that low-rank adapters cannot recover.
*   **Uniform Per-Tensor Scaling**: Scaling must remain per-channel or per-group to preserve attention head variance.
