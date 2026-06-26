## Research Prompt: Post-Training Ternary Quantization & Real-Model Integration for a 6GB-VRAM Fine-Tuning Pipeline (Target: Qwen3-0.6B, mid-2026)

### Context

We have built and empirically validated a custom training stack (PyTorch, native Windows 11, GTX 1660 Ti / 6GB VRAM) consisting of:
- `BitLinear` layers (BitNet b1.58-style ternary {-1,0,1} weights, AbsMean quantization, Straight-Through Estimator, dynamic lambda blending, pre-projection RMSNorm), with optional activation checkpointing.
- Block-coordinate-descent optimizers (BAdam, BREAD/landscape-correction signSGD for inactive blocks, and a corrected `BlockCyclingOptimizer` that genuinely evicts Adam momentum state when a block goes inactive).
- Custom Triton kernels for fused linear+cross-entropy and RMSNorm.
- E8 lattice quantization and SLERP/DARE-TIES merge utilities.

All of this has so far only been validated on (a) synthetic shapes and (b) a tiny **from-scratch** 2-layer transformer trained on BANKING77 (real data, real labels, ~9,993 examples). We found two important empirical results that should inform this research:
1. A real block-coordinate-descent rotation schedule (one active block at a time, others get stateless signSGD) cost ~11 percentage points of accuracy at 3 epochs versus letting every block update with full Adam every step.
2. Optimizer-state memory savings from block-cycling don't show up until the model is large/deep enough that optimizer state (not activations) dominates VRAM - they were invisible on our toy 2-layer model.

We are now moving to a **real pretrained model**: **Qwen3-0.6B** (dense, Apache 2.0, ~1.2GB FP16). The goal is to swap selected `nn.Linear` layers for `BitLinear` and fine-tune within a 6GB VRAM budget. Before doing that, we need a grounded research pass - we have been burned before in this project by AI-generated claims that sounded rigorous but were either fabricated citations or true-but-irrelevant math (e.g., Weyl group isometries being stated as if they implied something about program semantics). **Every claim in the research artifact should be traceable to a real, named, dated source** (paper, model card, repo, benchmark) - flag explicitly anywhere you are inferring/estimating rather than citing.

### What we need answered

**1. Qwen3-0.6B architecture specifics (needed to know exactly what to swap)**
- Exact layer count, hidden size, number of attention heads/KV heads (GQA or MHA?), head dimension, MLP intermediate size, activation function, normalization scheme (pre-norm RMSNorm? placement relative to residual?), positional encoding (RoPE variant/theta), vocab size, whether embedding/output projection weights are tied.
- Which specific named `nn.Linear` modules exist in the HuggingFace `transformers` implementation (e.g., `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`) so we can map our `BitLinear` swap precisely.

**2. Post-training ternary/1-bit quantization of *already-pretrained* dense LLMs (not training BitNet from scratch)**
- This is a different problem than training a BitNet model from scratch (the original BitNet b1.58 paper's setting). What published methods exist specifically for converting an existing full-precision pretrained model's linear layers to ternary or 1-bit weights post-hoc, with fine-tuning to recover quality? (e.g., look for work resembling "BitDistill," "OneBit," "BinaryLLM," or anything published 2024-2026 addressing this exact conversion problem.)
- What accuracy-recovery curves/timelines have been reported (how many fine-tuning steps/tokens/epochs were needed to recover how much of the original model's quality after ternary conversion) - we need this to set a realistic, evidence-based pass/fail bar for our Phase 2 gate rather than guessing a number.
- Is there a consensus on which layers benefit most/least from ternary conversion (e.g., is it common to leave embeddings, the final LM head, or certain layers at higher precision while quantizing attention/MLP projections)?

**3. Existing tooling for HuggingFace `Linear`-swap quantization experiments**
- Are there existing open-source libraries/scripts (2025-2026) that already implement "walk a HF model, replace target `nn.Linear` modules with a custom quantized layer, then fine-tune" - even if not BitNet-specific - that we could borrow patterns or gotchas from instead of reinventing layer-surgery code? Name specific repos/tools with links if they exist.

**4. Triton/kernel libraries at real (~150K) vocabulary scale**
- What are the current (2026) best-practice implementations of fused linear+cross-entropy Triton kernels (e.g., Liger Kernel, Unsloth's kernels, or anything newer) actually doing differently at real vocab sizes (100K-250K) versus a naive implementation? We previously had a kernel that was ~2,000x slower than baseline due to a non-parallelized vocab loop and register-spilling tiles, then fixed it to ~5x slower at a *toy* 5,000-word vocab - we need to know what block-size/tiling choices established kernels use at real vocab scale so we're not rediscovering the same mistakes at 30x the size.

**5. Recent literature on block-coordinate-descent optimizers (BAdam/BREAD follow-ups, 2025-2026)**
- Has anything been published since the original BAdam (ICML 2024-ish) and BREAD/landscape-correction papers that specifically addresses the accuracy-cost of infrequent block activation (i.e., better rotation schedules, adaptive block sizing, or hybrid schemes that recover more of full-Adam's quality while keeping memory bounded)? We found a real ~11pp accuracy gap with naive round-robin rotation and want to know if anyone has a better schedule with evidence it works.

**6. Windows-11-native gotchas at this scale**
- Any known issues specifically with loading/fine-tuning Qwen3-family models via native Windows 11 + Triton (MSVC toolchain) + a 6GB consumer GPU, beyond what we've already solved (triton-windows fork, MSVC Build Tools 2022 path wiring, `USE_MSVC` env var).

### Format requested
For each numbered section above, give a direct answer with inline citations (paper title + year, repo name + link, or model card link). If something can't be found or is uncertain, say so explicitly rather than filling the gap with a plausible-sounding but unsourced claim - this project has specifically been burned by that failure mode before.
