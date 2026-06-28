# Qwen Finetune Boundary LCSB Smoke

## Purpose

Validate the Qwen finetune script after adding target-family selection and
boundary layer exclusions. The critical regression this covers is the
interaction between boundary-isolated BitLinear blocks and LCSB wrappers:
`collect_bitlinear_layer_blocks()` skips excluded layers, while
`apply_lcsb_wrappers()` wraps every decoder layer. The active LCSB wrapper must
therefore be offset by the excluded start-layer count.

This is an infrastructure smoke, not a model-quality proof.

## Verification

Unit and regression tests:

```powershell
python -m py_compile examples\qwen_finetune.py tests\test_qwen_finetune_controls.py
python -m pytest tests -q
```

Result:

```text
142 passed, 3 warnings
```

GPU smoke:

```powershell
python examples\qwen_finetune.py --steps 5 --target-family attention_gate --exclude-start-layers 2 --exclude-end-layers 2
```

Hardware:

```text
NVIDIA GeForce GTX 1660 Ti
```

Result:

| Configuration | Perplexity | Peak VRAM MB | Time |
|---|---:|---:|---:|
| Frozen, lambda=0 reference | 50.33 | - | - |
| Frozen, lambda=1 zero-shot | 120731.86 | - | - |
| BlockCyclingOptimizer | 6276.78 | 3656.25 | 5.7s |
| BlockCyclingOptimizer + LCSB | 113961.70 | 3111.32 | 1.2s |

Gates:

```text
Gate - runs under 6GB VRAM: PASS
Gate - block-cycling beats zero-shot quant baseline: PASS
Gate - block-cycling + LCSB beats zero-shot quant baseline: PASS
```

## Notes

- The LCSB path completed backward and training without the detached-gradient
  crash described in the clean-room review.
- Boundary exclusions now drive both BitLinear surgery and LCSB active-wrapper
  selection.
- `fresh_model()` still supports the default core Qwen target set when no
  explicit target family is passed.
- Empty BitLinear block selections now fail early with a clear configuration
  error instead of surfacing a generic optimizer empty-parameter error.
- The LCSB perplexity in this 5-step smoke is still poor. Use the longer
  held-out generation-quality workflow for real model-quality decisions.
