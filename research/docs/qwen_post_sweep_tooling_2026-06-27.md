# Qwen Post-Sweep Tooling Hardening - 2026-06-27 (session 4)

## Context

Following the 6-cell targeted adapter sweep (commit e31ab1e), which showed:

- Best compressed-adapter held-out F1: 0.0894 (qkv / 5e-5), vs prior NF4 target 0.1679
- `attention_gate` at high LR recovers validation loss but collapses generation
- `qkv` at low LR gives the most word-like outputs but low recovery

Three tooling changes prepare for the next experiment pass:

1. Re-run v3 baselines for an apples-to-apples comparison
2. Increase held-out generation coverage so small F1 deltas are meaningful
3. Add intermediate projection families as sweep options

## Changes

### examples/qwen_baseline_compare.py

- `--corpus-jsonl` default: v1 -> v3
- `--generation-split` default: test -> validation (covers the 8 natural held-out QA rows)
- `--generation-records` default: 4 -> 12 (covers full natural val + engineering val)

### examples/qwen_adapter_smoke.py

- `--generation-records` default: 4 -> 12
- `--checkpoint-generation-records` default: 4 -> 12

This means every checkpoint selection decision and every final eval now
samples 12 records instead of 4, making F1 differences 3x more stable.

### examples/qwen_vram_smoke.py (TARGET_FAMILIES)

Added two intermediate projection families:

| Key | Modules |
| --- | --- |
| `qkv_output` | k_proj, o_proj, q_proj, v_proj |
| `qkv_gate` | gate_proj, k_proj, q_proj, v_proj |

These sit between the two tested extremes (`qkv` and `attention_gate`) and
can be passed directly to `--families` in the rank sweep.

## Next Proof Runs

### Step 1: v3 baseline comparison (apples-to-apples with the sweep)

```powershell
python examples\qwen_baseline_compare.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl `
  --include-bitsandbytes-8bit `
  --include-bnb-4bit `
  --json-out artifacts\qwen_baseline_compare_v3.json
```

### Step 2: Intermediate family sweep at qkv-optimal LR (5e-5)

```powershell
python examples\qwen_adapter_rank_sweep.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v3.jsonl `
  --ranks 8 `
  --lrs 5e-5 2e-4 `
  --families qkv qkv_output qkv_gate `
  --min-generation-score-to-continue 0.05 `
  --summary-json-out artifacts\sweep_r8_intermediate_family_v3.json `
  --json-out artifacts\sweep_r8_intermediate_family_v3.json
```

This is 6 cells (1 rank x 2 LRs x 3 families). The early-stop gate cuts
any cell that does not reach generation score 0.05 after the first eval.
