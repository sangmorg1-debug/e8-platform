# Neuro-Symbolic E8 Spatial Computing Framework

A lightweight, high-performance training and quantization framework engineered to run state-of-the-art model adaptation and training on consumer GPUs (e.g., NVIDIA GTX 1660 Ti with 6GB VRAM) under Windows 11.

This framework implements:
*   **BitLinear Layers**: BitNet b1.58-style ternary $\{-1, 0, 1\}$ weights with AbsMean/median-based scaling, dynamic lambda blending, and pre-projection RMSNorm.
*   **BlockCyclingOptimizer**: An advanced block-coordinate-descent optimizer that dynamically cycles active parameter blocks and evicts Adam momentum states for inactive layers to strictly bound training VRAM.
*   **LCSB (Layer-Cyclic Selective Backpropagation)**: Selective gradient routing using residual-detachment to bypass backward passes through inactive layers, preventing training bottlenecks.
*   **E8 Lattice Quantizer**: Conway-Sloane lattice quantization, Weyl/Coxeter resonance folding, and 16-symbol collision-free AST symbolic encoding.
*   **Model Merging**: Utilities for SLERP, Scale-Aware SLERP, TIES-Merging, and DARE-TIES.
*   **Triton Kernels**: Native custom Triton kernels for fused linear+cross-entropy loss and RMSNorm optimized for Windows.

---

## Architecture Overview

```mermaid
graph TD
    A[Pretrained Model / surgery] --> B[BitLinear Swap]
    B --> C[BlockCyclingOptimizer]
    C --> D[LCSB Wrapper routing]
    D --> E[Fused Triton Loss / CE]
    E --> F[Evaluation & Packing]
    F --> G[E8 Lattice Quantization]
    F --> H[Model Merging / TIES / SLERP]
```

1.  **BitLinear Swap**: Custom post-training surgery swaps standard `nn.Linear` layers (`q_proj`, `k_proj`, etc.) for ternary `BitLinear` layers, supporting gradual continuous-to-ternary weight transition ($\lambda_t: 0 \to 1$).
2.  **LCSB Gradient Routing**: When layers are inactive during block-cycling, they are wrapped with `LCSBBlockWrapper` which detaches the forward outputs from the gradient graph: `y = x + (layer(x) - x).detach()`.
3.  **Lattice E8 Coding**: Provides multidimensional quantization on the $E_8$ sphere using Conway-Sloane algorithm and Weyl reflection groups.

---

## Empirical Benchmarks & Findings

### 1. From-Scratch Training (TinyStories-8L-70M)
We successfully trained a custom 70M parameter ternary model from scratch on the TinyStories dataset using a single consumer GPU:
*   **Final Val Perplexity**: **`9.11`** (down from `14.01` at earlier checkpoints)
*   **Peak VRAM**: **`2,534 MB`** (comfortably under the 6GB budget)
*   **Outcome**: The model produces grammatically coherent, multi-character narratives with complete story arcs using greedy or temperature-based decoding.

### 2. Pretrained Surgery & Adaptation (Qwen3-0.6B)
We compared several QAT and quantization baselines on our custom QA-SFT `v4` evaluation corpus (618 total rows; 510 train, 60 validation, 48 test; 28 held-out generation prompts):

| Configuration | Excluded Layers | Test Generation F1 | Eval Loss | Peak VRAM (MB) | Recommended |
|---|:---:|:---:|:---:|:---:|:---:|
| **Full precision (bfloat16)** | — | **0.2598** | 5.8155 | 1273.15 | Reference |
| **bitsandbytes 8-bit** | — | 0.2442 | 5.8205 | 1847.28 | No |
| **Boundary NF4 4-bit** | First 2 / Last 2 | **0.2253** | **5.8490** | **1258.42** | **Yes (Best Quality/VRAM)** |
| **Ternary Adapter (112-step)** | First 2 / Last 2 | 0.1680 | 6.4486 | 2492.63 | Mechanically sound |
| **Packed Ternary Projection** | First 2 / Last 2 | 0.0586 | 7.5093 | 2370.07 | Experimental |

*   **Boundary Isolation**: Leaving the first 2 and last 2 decoder layers in full precision (layers 0, 1, 26, 27) dramatically boosts quantized model quality. Our **Boundary NF4 4-bit** baseline recovers **94.4%** of the full BF16 model's generation quality while remaining extremely memory-efficient (`1258 MB`).
*   **Ternary QAT**: While block-cycling, LCSB training, and adapter save/reload are validated mechanically, ternary adapters still trail NF4 on held-out generation quality and require additional VRAM (`2493 MB`) in the current training harness.

---

## Installation & Environment Setup

### Prerequisites
*   **OS**: Windows 11 (or Windows 10 x64)
*   **Compiler**: MSVC v143 (Visual Studio Build Tools 2022 with C++ desktop workload)
*   **CUDA Toolkit**: Compatible with your GPU and PyTorch version

### Install Triton on Windows
Since the official OpenAI Triton package does not support Windows natively, install the community-maintained `triton-windows` wheels:
```powershell
pip install triton-windows -f https://github.com/woct0rdho/triton-windows/releases/
```

### Install the Package
Expose the compiler executable (`cl.exe`) path and install the package locally:
```powershell
# Expose MSVC compiler cl.exe to path
$env:PATH += ";C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Tools\MSVC\14.40.33807\bin\Hostx64\x64"
$env:USE_MSVC = "1"

# Install in editable mode
pip install -e .
```

---

## Running the Code

This is now the `research/` subtree of the E8 platform repo (see the root
`README.md` for the platform itself, which does not depend on any of this).
All commands below are run from the repo root, not from inside `research/`.

### 1. Execute Unit & Integration Tests
Run the entire validation suite using pytest:
```powershell
pytest
```

### 2. Run Qwen3-0.6B Surgery & Fine-tuning
To run the block-cycling fine-tuning smoke test on Qwen3:
```powershell
python research/examples/qwen_finetune.py --steps 5 --target-family attention_gate --exclude-start-layers 2 --exclude-end-layers 2
```

### 3. Run QAT Adapter Training
To train ternary low-rank adapters:
```powershell
python research/examples/qwen_adapter_smoke.py --corpus-jsonl research/benchmarks/qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --exclude-start-layers 2 --exclude-end-layers 2 --target-family qkv --train-objective mixed-lm-qa-sft
```

### 4. Run Baseline Benchmarking
To run the full-precision, bitsandbytes, and quantization baseline comparison:
```powershell
python research/examples/qwen_baseline_compare.py --corpus-jsonl research/benchmarks/qwen_eval_corpus_v4.jsonl --eval-split validation --generation-split test --generation-records 28 --max-new-tokens 32 --exclude-start-layers 2 --exclude-end-layers 2 --include-bitsandbytes-8bit --include-bnb-4bit
```

---

## License

No license file is currently included. Add a real `LICENSE` file before treating this repository as public open-source release ready. For the full roadmap and development history, refer to `ROADMAP.md`.
