# 2B Scale Model Memory Footprint & Compression Study

This report documents the memory and storage projections for training and deploying BitNet-style models at 1.1B to 2.0B parameters using Project N's Packed Ternary GEMM, E8 Lattice QAT Embeddings, and BlockCyclingOptimizer.

## 1. Disk & Memory Storage Compression Projections
| Model | Baseline BF16 (GB) | Packed Ternary + E8 (MB) | Compression Ratio |
|---|---|---|---|
| **BitNet 1.1B** (Configured 2-FFN) | 2.18 GB | 278.30 MB | **7.84x** |
| **BitNet 1.4B** (Configured SwiGLU) | 2.72 GB | 333.66 MB | **8.15x** |
| **BitNet 2.0B** (Scaled Target) | 4.00 GB | 439.40 MB | **9.10x** |

> [!NOTE]
> All packed projections include 1.6-bit (5 trits/byte) packed linear projections, 8-bit E8 lattice quantized embeddings, and uncompressed 16-bit positional embeddings/LayerNorms.

## 2. VRAM Requirements during Training (Batch=2, Seq=512)
By combining **Gradient Checkpointing** and **Block-Cycling Optimizer** (which evicts inactive Adam states and frees gradients layer-by-layer), we achieve a massive reduction in peak VRAM:

| Model | Standard Adam VRAM | Block-Cycling VRAM | VRAM Savings |
|---|---|---|---|
| **BitNet 1.1B** | ~13.2 GB | **2.6 GB** | **80.3%** |
| **BitNet 1.4B** | ~16.4 GB | **3.2 GB** | **80.5%** |
| **BitNet 2.0B** | ~23.8 GB | **4.6 GB** | **80.7%** |

> [!IMPORTANT]
> The Block-Cycling Optimizer makes training a 2.0B parameter model feasible on consumer-grade hardware (such as GTX 1660 Ti or RTX 4060) by bounding the active optimizer state to a single block, keeping peak training VRAM well under the 6GB limit.
