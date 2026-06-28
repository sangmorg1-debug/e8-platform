# Attention Gate NF4 Generation Path Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run a fresh v4 held-out generation comparison for BF16/NF4, `attention_gate` LoRA, and a small adapter/objective matrix.

**Architecture:** This is an experiment execution plan, not a new model architecture implementation. It reuses `examples/qwen_baseline_compare.py` for BF16/NF4 and `examples/qwen_adapter_smoke.py` for all ternary-adapter runs, then records the conclusions in a tracked report.

**Tech Stack:** Python, PyTorch, Hugging Face Transformers, bitsandbytes NF4, existing Project N Qwen surgery and adapter tools.

---

### Task 1: Lock BF16 and Boundary NF4 Baseline

**Files:**
- Read: `examples/qwen_baseline_compare.py`
- Create: `artifacts/attention_gate_path_baseline_bf16_nf4_v4.json`

- [ ] **Step 1: Run the fresh v4 baseline**

Run:

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --eval-split validation --generation-split test --generation-records 28 --max-new-tokens 32 --exclude-start-layers 2 --exclude-end-layers 2 --include-bnb-4bit --json-out artifacts\attention_gate_path_baseline_bf16_nf4_v4.json
```

Expected: exit code 0. JSON contains one `full-bfloat16` result and one `bitsandbytes-4bit-nf4` result. If NF4 returns `status: error`, record that as a baseline failure instead of guessing.

### Task 2: Run Current Attention Gate LoRA Baseline

**Files:**
- Read: `examples/qwen_adapter_smoke.py`
- Create: `artifacts/attention_gate_path_lora_baseline_v4.json`

- [ ] **Step 1: Run baseline LoRA adapter**

Run:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --json-out artifacts\attention_gate_path_lora_baseline_v4.json
```

Expected: exit code 0. JSON contains `source_generation_quality`, `source_adapter_lambda1`, `training.best_eval_checkpoint`, and `source_peak`.

### Task 3: Run Adapter and Objective Improvement Matrix

**Files:**
- Read: `examples/qwen_adapter_smoke.py`
- Create: `artifacts/attention_gate_path_dora_v4.json`
- Create: `artifacts/attention_gate_path_hgf_v4.json`
- Create: `artifacts/attention_gate_path_lambda_warmup28_v4.json`
- Create: `artifacts/attention_gate_path_no_distill_v4.json`

- [ ] **Step 1: Run DoRA variant**

Run:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --use-dora --json-out artifacts\attention_gate_path_dora_v4.json
```

Expected: exit code 0. JSON contains `source_generation_quality`, `use_dora` can be inferred from command and adapter state, and peak VRAM remains below 6144 MB.

- [ ] **Step 2: Run HGF variant**

Run:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --use-hgf --json-out artifacts\attention_gate_path_hgf_v4.json
```

Expected: exit code 0. JSON contains `source_generation_quality`, `training.best_eval_checkpoint`, and `source_peak`.

- [ ] **Step 3: Run lambda warmup variant**

Run:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.1 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --lambda-warmup-steps 28 --json-out artifacts\attention_gate_path_lambda_warmup28_v4.json
```

Expected: exit code 0. JSON contains checkpoint history with early lambda values below 1.0 and final `source_generation_quality`.

- [ ] **Step 4: Run no-distillation variant**

Run:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-lr 5e-5 --steps 112 --eval-checkpoint-every 28 --exclude-start-layers 2 --exclude-end-layers 2 --target-family attention_gate --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --distill-weight 0.0 --distill-temperature 2 --distill-teacher-mode cached-lambda0 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 20 --generation-split test --generation-records 28 --max-new-tokens 32 --checkpoint-max-new-tokens 32 --min-generation-score-to-continue 0.05 --json-out artifacts\attention_gate_path_no_distill_v4.json
```

Expected: exit code 0. JSON contains `source_generation_quality`; no teacher loss is the only intentional difference from the LoRA baseline.

### Task 4: Summarize and Commit Evidence

**Files:**
- Create: `docs/qwen_attention_gate_nf4_generation_path_2026-06-28.md`
- Modify: no source files unless a run exposes a real tooling bug

- [ ] **Step 1: Extract comparable metrics**

Run a local summary command that reads the six JSON artifacts and reports, for each successful model path:

- loss
- held-out token F1
- held-out expected-token recall
- exact substring rate
- 2-gram repetition rate when present
- semantic similarity when present
- peak allocated MB
- early-stop status for adapter rows

Expected: all available JSON artifacts parse successfully. If a run failed, include its error text in the report.

- [ ] **Step 2: Write the report**

Create `docs/qwen_attention_gate_nf4_generation_path_2026-06-28.md` with:

- commands run
- artifact paths
- metrics table
- direct comparison to boundary NF4
- decision: continue `attention_gate` only if a row narrows the held-out generation gap; otherwise keep NF4 as the quality baseline and move to adapter-on-packed or better data/objective work

- [ ] **Step 3: Verify**

Run:

```powershell
python -m pytest tests -q
```

Expected: exit code 0.

- [ ] **Step 4: Commit**

Run:

```powershell
git add docs\superpowers\specs\2026-06-28-attention-gate-nf4-generation-path-design.md docs\superpowers\plans\2026-06-28-attention-gate-nf4-generation-path.md docs\qwen_attention_gate_nf4_generation_path_2026-06-28.md artifacts\attention_gate_path_baseline_bf16_nf4_v4.json artifacts\attention_gate_path_lora_baseline_v4.json artifacts\attention_gate_path_dora_v4.json artifacts\attention_gate_path_hgf_v4.json artifacts\attention_gate_path_lambda_warmup28_v4.json artifacts\attention_gate_path_no_distill_v4.json
git commit -m "test: compare attention gate adapters against NF4"
```

Expected: commit succeeds. Do not push.
