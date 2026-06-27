# Codex Chat Export Since Project N Handoff - 2026-06-27

This is a local export of the work performed after the Project N handoff prompt
describing the ternary/E8/Qwen direction. It is not a raw platform transcript;
it is a faithful engineering record of the user requests, implemented changes,
commands, measured proof results, commits, and current conclusions.

Repository: `E:\N`

Current branch: `master`

Current HEAD:

```text
cc40ab2 Add Qwen adapter and baseline comparison probes
```

Working tree at export time:

```text
clean
```

## Starting Context

The handoff described Project N as a custom framework for compressed model
training on consumer GPUs:

- replace full-precision weights with ternary `-1/0/+1` style projections,
- use block-cycling optimizer state so only one layer block is actively trained,
- use E8 lattice machinery for structured quantization/compression,
- use custom Triton kernels for packed ternary operations,
- move from toy proof to real Qwen3-0.6B layer surgery under a 6GB VRAM target.

The first user request after that handoff was:

```text
do:
Replace example-local Qwen swap helpers with this core API.
Add a VRAM-accounting dry run: load Qwen, swap layers, freeze non-BitLinear params, collect blocks, initialize BlockCyclingOptimizer.
Run a tiny training smoke and measure peak VRAM under the 6GB target.
```

The subsequent direction evolved into:

- improve recovery above 70% at lambda 1.0 while staying under 6GB,
- stop pursuing full ternary everything blindly,
- find the best hybrid compression target,
- prove pack/save/reload equivalence,
- evaluate held-out generation quality instead of validation loss only,
- add E8 embedding compression separately and measure damage,
- change objective/data instead of only checkpoint selection,
- try more supervised data, low-rank/full-precision adapters, and standard
  quantization baselines.

## Commit Timeline

Relevant commits since the source baseline:

```text
cc40ab2 Add Qwen adapter and baseline comparison probes
28713c1 Add Qwen mixed objective generation probes
c0373a9 Add Qwen QA-SFT training objective
c199bee Select Qwen checkpoints by generation quality
1f3cfc1 Add Qwen held-out corpus generation gate
1dfc63d Find Qwen hybrid ternary target
3dc9804 Add Qwen online distillation objective
9543ffd Add Qwen checkpoint selection and ablations
a4e6afa Add Qwen recovery sweep tooling
b9b6d4c Improve Qwen recovery smoke training
3e1f2a0 Add Qwen quality smoke gate
0f270db Initial Project N source baseline
```

## Work Completed

### 1. Qwen Core Surgery API

Added reusable Qwen surgery functionality in `neuro_symbolic/qwen_surgery.py`:

- `swap_linear_to_bitlinear()`
- `set_bitlinear_lambda()`
- `collect_bitlinear_layer_blocks()`

The example-local swap logic was replaced by this core API. The API supports
target families such as attention projections, MLP projections, and hybrid
sets.

### 2. Qwen VRAM Dry Run and Smoke Training

Added Qwen VRAM smoke tooling:

- `examples/qwen_vram_smoke.py`
- `examples/qwen_integration.py`
- `tests/test_qwen_vram_smoke.py`

The dry run loads Qwen3-0.6B, swaps linear layers to `BitLinear`, freezes
non-BitLinear parameters, collects block groups, initializes
`BlockCyclingOptimizer`, and records CUDA memory snapshots.

Early measured numbers on the real GPU:

| Stage | Peak/allocated VRAM |
| --- | ---: |
| Model load | 2274 MB |
| After surgery | 2310 MB |
| After 1 train step | 2471 MB |
| After block 0 to 1 transition | 2485 MB |
| Optimizer state entries | 7 |

This stayed under the 6144 MB consumer-GPU target.

### 3. Recovery Sweep and Training Stabilization

Added recovery sweep tooling and training fixes:

- schedule sweeps,
- checkpoint selection,
- loss/recovery summaries,
- interleaved/cyclic training options,
- optimizer state handling improvements,
- measured validation recovery at lambda 1.0.

Important result:

- Blind full-ternary compression remained too damaging.
- Hybrid compression was required.

### 4. Architecture Ablation

Ran architecture-level ablations rather than more blind schedule sweeps.

The key conclusion:

```text
MLP-heavy compression is the hard path.
attention_gate is the useful baseline target.
```

The project stopped trying to make full ternary everything work in this pass.

### 5. Distillation Objective

Added cached/lambda0 teacher distillation:

- train lambda 1.0 compressed path against the same model at lambda 0.0,
- support cached teacher logits,
- support teacher token modes later used by QA-SFT and mixed objectives.

Baseline direction selected:

```text
attention_gate + cached teacher distill weight 2
```

### 6. Hybrid Target Search

Tested hybrid compression targets such as attention plus selected MLP
projections.

Current practical target:

```text
attention_gate
```

This means compress:

- `q_proj`
- `k_proj`
- `v_proj`
- `o_proj`
- `gate_proj`

and leave harder projections full precision for now.

### 7. Persistent Pack/Reload and E8 Embedding Damage

Added proof paths for:

- projection-only packed save/reload,
- projection plus E8 embedding compression,
- reload equivalence checks,
- E8 damage isolation.

Important measured result from `docs/qwen_eval_corpus_generation_e8_2026-06-27.md`:

| Metric | Value |
| --- | ---: |
| Lambda 0 reference validation loss | 6.4451 |
| Zero-shot lambda 1 validation loss | 13.8218 |
| Best validation checkpoint | step 112 |
| Best held-out recovery | 78.76% |
| Source packed lambda 1 validation loss | 8.0121 |
| Projection-only reload validation loss | 8.0188 |
| Projection-only reload delta | 0.0067 |
| E8 embedding loss delta vs projection-only reload | 0.0097 |
| Source peak VRAM | 4788.85 MB |
| Projection-only reload peak VRAM | 2426.54 MB |
| Projection+E8 reload peak VRAM | 3617.73 MB |

Bug found and fixed:

```text
Hadamard cache was keyed only by dimension, causing dtype mismatch on E8 reload.
The cache is now keyed by (dimension, dtype).
```

Negative result:

```text
Generation quality was not usable; completions collapsed to repeated tokens.
```

### 8. Held-Out Generation Gate

Added held-out prompt-answer evaluation so checkpoint selection can optimize
generation quality, not just validation loss.

The generation scorer is deterministic lexical scoring:

- exact substring rate,
- token-overlap F1,
- expected-token recall.

This intentionally avoids relying on an LLM judge for the core proof.

### 9. QA-SFT Objective

Added answer-supervised QA-SFT:

- prompt/question labels masked out,
- padding labels masked out,
- supervised loss applies only to answer tokens.

Result:

```text
QA-SFT changed the training signal, but by itself did not solve generation
collapse.
```

### 10. Mixed LM + QA-SFT Objective

Added mixed objective support:

- `--train-objective mixed-lm-qa-sft`
- `--mixed-qa-ratio`
- document LM batches plus answer-supervised QA batches,
- distillation token modes:
  - `all`
  - `context`
  - `supervised`

Measured in `docs/qwen_mixed_objective_generation_2026-06-27.md`:

| Metric | Prior LM baseline | QA-SFT, 37 train prompts | Mixed, distill 2 all | Mixed, distill 0.5 context |
| --- | ---: | ---: | ---: | ---: |
| Best checkpoint | step 84 | step 28 | step 28 | step 56 |
| Best validation recovery | 77.49% | 57.14% | 64.24% | 67.25% |
| Validation generation score | 0.1711 | 0.1235 | 0.1627 | 0.0667 |
| Source held-out token F1 | 0.0143 | 0.0398 | 0.0365 | 0.0000 |

Conclusion:

```text
The objective changes helped engineering signals but did not produce a useful
assistant-quality compressed model.
```

### 11. Larger Train QA Corpus

Regenerated `benchmarks/qwen_eval_corpus_v1.jsonl` with train-only prompt
augmentation:

```powershell
python examples\qwen_eval_corpus.py --out benchmarks\qwen_eval_corpus_v1.jsonl --min-records 120 --train-prompt-augmentations 8
```

Current checked-in corpus:

| Split | Records | Prompt rows |
| --- | ---: | ---: |
| train | 480 | 333 |
| validation | 52 | 12 |
| test | 32 | 12 |

All `qa-aug-*` rows are train-only. Validation and test remain held out.

### 12. Larger Data on Existing Compressed Path

Proof command:

```powershell
python examples\qwen_hybrid_pack_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 64 --eval-batches 8 --steps 56 --distill-weight 2 --distill-token-mode all --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_mixed_lm_qa_aug64_distill2_all_generation_smoke56.json --pack-out artifacts\qwen_attention_gate_mixed_lm_qa_aug64_distill2_all_generation_smoke56_projection_only_packed.pt --max-loss-delta 0.10
```

Measured result:

| Metric | Value |
| --- | ---: |
| Best checkpoint | step 28 |
| Best validation recovery | 67.50% |
| Best validation generation score | 0.0000 |
| Source validation loss | 8.5435 |
| Pack/reload loss delta | 0.0007 |
| Held-out exact rate | 0.00 |
| Held-out token F1 | 0.0000 |
| Held-out expected-token recall | 0.0000 |
| Peak source VRAM | 1933.17 MB |
| Reload peak VRAM | 2426.60 MB |

Conclusion:

```text
More supervised rows alone did not make the compressed model useful.
```

### 13. Low-Rank Adapter Strategy

Added local adapter support in `neuro_symbolic/qwen_surgery.py`:

- `LowRankAdapter`
- `add_low_rank_adapters()`
- `collect_low_rank_adapter_parameters()`
- `freeze_non_adapter_parameters()`

The adapter wraps a Linear-like or `BitLinear` projection and starts as an exact
zero-delta wrapper because `lora_b` is zero-initialized.

Added proof script:

```text
examples/qwen_adapter_smoke.py
```

Proof command:

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --train-objective mixed-lm-qa-sft --mixed-qa-ratio 0.67 --seq-len 64 --train-batches 64 --eval-batches 8 --steps 56 --adapter-rank 4 --adapter-alpha 8 --adapter-lr 0.0005 --distill-weight 0.5 --distill-token-mode context --checkpoint-selection generation --checkpoint-generation-split validation --checkpoint-generation-records 4 --checkpoint-max-new-tokens 32 --generation-records 4 --max-new-tokens 32 --json-out artifacts\qwen_attention_gate_lora_r4_mixed_aug64_distill05_context_generation_smoke56.json
```

Measured result:

| Metric | Value |
| --- | ---: |
| Added adapters | 140 |
| Trainable adapter tensors | 280 |
| Trainable adapter parameters | 1,605,632 |
| Best generation-selected checkpoint | step 28 |
| Step 28 validation recovery | 71.49% |
| Step 28 validation generation score | 0.0989 |
| Step 56 validation recovery | 75.66% |
| Step 56 validation generation score | 0.0000 |
| Source held-out exact rate | 0.00 |
| Source held-out token F1 | 0.0455 |
| Source held-out expected-token recall | 0.0263 |
| Peak source VRAM | 1725.37 MB |

Conclusion:

```text
Low-rank adapters are the first current path to cross 70% validation recovery
under 6GB, but held-out generation quality is still far below useful.
```

### 14. Direct Baseline Comparison

Added baseline comparison script:

```text
examples/qwen_baseline_compare.py
```

Proof command:

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v1.jsonl --eval-batches 8 --generation-records 4 --max-new-tokens 32 --include-bitsandbytes-8bit --json-out artifacts\qwen_baseline_compare_bfloat16_bnb8_generation.json
```

Full bf16 baseline:

| Metric | Value |
| --- | ---: |
| Validation loss | 5.8155 |
| Held-out exact rate | 0.00 |
| Held-out token F1 | 0.1805 |
| Held-out expected-token recall | 0.2303 |
| Generation selection score | 0.4108 |
| Peak allocated VRAM | 1273.15 MB |

bitsandbytes 8-bit baseline:

```text
status: error
AttributeError: 'Qwen3ForCausalLM' object has no attribute 'set_submodule'
```

Conclusion:

```text
The uncompressed bf16 baseline generates coherent natural language and clearly
beats the compressed paths on held-out lexical generation quality. The 8-bit
baseline is unresolved because it failed locally.
```

## Current Proof Documents

Project docs written or updated:

- `docs/qwen_recovery_sweep_2026-06-26.md`
- `docs/qwen_architecture_ablation_2026-06-26.md`
- `docs/qwen_distillation_objective_2026-06-26.md`
- `docs/qwen_hybrid_target_search_2026-06-26.md`
- `docs/qwen_eval_corpus_generation_e8_2026-06-27.md`
- `docs/qwen_generation_selected_checkpoint_2026-06-27.md`
- `docs/qwen_qa_sft_objective_2026-06-27.md`
- `docs/qwen_mixed_objective_generation_2026-06-27.md`
- `docs/qwen_adapter_baseline_comparison_2026-06-27.md`

Latest summary doc:

```text
docs/qwen_adapter_baseline_comparison_2026-06-27.md
```

## Latest Verification

Before committing `cc40ab2`, these checks passed:

```powershell
python -m py_compile neuro_symbolic\qwen_surgery.py neuro_symbolic\__init__.py examples\qwen_eval_corpus.py examples\qwen_baseline_compare.py examples\qwen_adapter_smoke.py examples\qwen_hybrid_pack_smoke.py examples\qwen_vram_smoke.py
```

```powershell
python -m pytest tests -q
```

Result:

```text
104 passed, 3 warnings in 15.74s
```

```powershell
git diff --cached --check
```

Result:

```text
passed
```

## Current Technical Meaning

What Project N has proven:

- real Qwen3-0.6B layer surgery works,
- selected projections can be replaced with `BitLinear`,
- lambda 0/lambda 1 switching works,
- block-cycling and adapter-only training stay below the 6GB target,
- packed save/reload equivalence works for projection-only compressed targets,
- E8 embedding compression can be loaded and measured separately,
- low-rank adapters can recover more than 70% of validation loss regression
  under 6GB,
- held-out generation gates and baseline comparison infrastructure exist.

What Project N has not proven yet:

- real-world useful assistant generation after compression,
- competitiveness against a working standard 8-bit/4-bit quantization baseline,
- persistent save/reload of adapter state,
- reliable improvement from train prompt augmentation alone,
- long-run generalization on natural non-template data.

Best honest current claim:

```text
Project N is a mechanically strong real-model compression research prototype.
Low-rank adapters on the compressed attention_gate target cross 70% validation
recovery under 6GB, but held-out generation quality is still not competitive
with the uncompressed bf16 baseline.
```

## Recommended Next Steps

1. Add persistent adapter save/reload:
   - save compressed target state,
   - save adapter state,
   - reload both,
   - verify loss and generation equivalence.

2. Repair or replace the standard quantization baseline:
   - fix bitsandbytes 8-bit if possible,
   - add 4-bit NF4 if supported,
   - compare VRAM, validation loss, and held-out generation.

3. Improve adapter strategy directly against generation quality:
   - try rank 8/16 adapters,
   - try targeted adapters on only the most damaged projection families,
   - keep validation/test prompt rows held out,
   - select checkpoints by held-out generation score.

4. Replace template augmentation with more natural supervised data:
   - more varied prompt forms,
   - more realistic answers,
   - more categories,
   - no leakage into validation/test.

5. Only then run longer training:
   - keep the same held-out generation gate,
   - stop if generation collapse persists,
   - report null results honestly.

