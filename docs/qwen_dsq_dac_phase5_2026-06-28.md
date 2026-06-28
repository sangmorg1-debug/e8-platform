# Qwen Phase 5 DSQ/DAC Completion Note (2026-06-28)

## What Landed

Phase 5 added two D2Quant-inspired recovery hooks for the Qwen ternary adapter path:

- **DSQ**: `BitLinear(..., use_dsq=True, dsq_alpha=...)` applies dynamic per-channel dual-scale preconditioning during the unfrozen ternary forward path. Qwen surgery only enables it for `down_proj`, where the SwiGLU MLP outlier problem is expected.
- **DAC**: `apply_dac_corrections(model, report_path)` wraps decoder `post_attention_layernorm` modules with `DACCorrectedRMSNorm`, subtracting calibrated mean-shift vectors before the original norm.

The adapter training smoke script now accepts:

```powershell
python examples\qwen_adapter_smoke.py `
  --use-dsq `
  --dsq-alpha 0.5 `
  --dac-report artifacts\activation_shift_report.json
```

The DAC calibration tool is:

```powershell
python scripts\calibrate_dac.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --json-out artifacts\activation_shift_report.json
```

## Proof Artifact

`artifacts/activation_shift_report.json` is a valid DAC report:

- format: `dac_activation_shift_v1`
- model: `Qwen/Qwen3-0.6B`
- layers: `28`
- vector width: `1024`

## Safety Fixes During Review

- `load_adapter_state()` now rejects DoRA/HGF architecture mismatches instead of registering missing `dora_m` or `hgf_gate` parameters during validation.
- `apply_dac_corrections()` validates all layer shift vector shapes before wrapping any layer, so malformed reports do not partially mutate the model.
- DSQ now handles non-contiguous activations via `reshape()` and broadcasts scaling across arbitrary leading dimensions.

## Verification

Commands run:

```powershell
python -m py_compile scripts\calibrate_dac.py examples\qwen_adapter_smoke.py neuro_symbolic\qwen_surgery.py neuro_symbolic\quantization.py
python -m pytest tests\test_qwen_surgery.py tests\test_adapter_save_reload.py tests\test_quantization.py -q
python -m pytest tests -q
```

Results:

- focused tests: `37 passed, 1 warning`
- full suite: `157 passed, 4 warnings`

## Next Measurement

Do not claim DSQ/DAC improves quality until a real GPU comparison is run against the current v4 boundary/NF4 baseline. The next useful experiment is a small cross-product:

- baseline QKV boundary ternary adapter
- QKV boundary + DSQ only
- QKV boundary + DAC only
- QKV boundary + DSQ + DAC

Optimize against held-out generation metrics, not validation loss alone.
