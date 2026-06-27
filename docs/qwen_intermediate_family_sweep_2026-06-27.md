# Qwen Intermediate Family Sweep and Baselines (v3) — 2026-06-27

## Goal

Measure the exact performance of the intermediate target families (`qkv`, `qkv_output`, `qkv_gate`) on the new `v3` corpus with expanded generation validation (12 records), and establish the apples-to-apples bitsandbytes baseline targets.

## Baselines to Beat (v3)

Determined by running `examples/qwen_baseline_compare.py`:

*   **`full-bfloat16`**: Validation loss: `5.8155`, Held-out token F1: `0.1756`, Peak VRAM: `1273.15 MB`
*   **`bitsandbytes-8bit`**: Validation loss: `5.8359`, Held-out token F1: `0.1696`, Peak VRAM: `1204.33 MB`
*   **`bitsandbytes-4bit-nf4`**: Validation loss: `5.9023`, Held-out token F1: `0.1562`, Peak VRAM: `967.23 MB`

## Sweep Results

Target: `rank=8` with learning rates `[5e-5, 2e-4]` across three intermediate families.

| target_family | rank | lr | adapter_params | best_val_recovery_pct | best_generation_score | held_out_token_f1 | peak_allocated_mb | beats_nf4_f1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qkv` | 8 | 5e-05 | 1,605,632 | 31.71% | 0.1639 | 0.0386 | 1704.33 | False |
| `qkv` | 8 | 0.0002 | 1,605,632 | 56.35% | 0.2514 | **0.0634** | 1704.33 | False |
| `qkv_output` | 8 | 5e-05 | 2,293,760 | 60.49% | 0.0967 | 0.0238 | 1722.33 | False |
| `qkv_output` | 8 | 0.0002 | 2,293,760 | **72.53%** | 0.1770 | 0.0305 | 1722.33 | False |
| `qkv_gate` | 8 | 5e-05 | 2,523,136 | 36.91% | 0.0194 | 0.0298 | 1716.65 | False |
| `qkv_gate` | 8 | 0.0002 | 2,523,136 | 56.26% | 0.1030 | 0.0445 | 1716.65 | False |

## Interpretations

1.  **Validation Loss is a Deceptive Optimizer**:
    `qkv_output` at `lr=2e-4` achieves a high **72.53%** validation recovery but degrades to **0.0305** generation F1. The model is collapsing during generation even when loss matches continuous weights.
2.  **`qkv` has the best generation quality but lowest loss recovery**:
    `qkv` at `lr=2e-4` maintains the highest F1 (**0.0634**), indicating that leaving `o_proj` and MLP gate uncompressed is crucial for generation behavior.
3.  **NF4 Target Remains Unbeaten**:
    Standard quantization (NF4) remains superior on both quality (F1 0.1562) and VRAM (967 MB vs 1704 MB).
