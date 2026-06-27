# Qwen GPU Rank Sweep and Bitsandbytes Baselines - 2026-06-27

## Goal

Run the three GPU proof commands queued after adapter persistence landed:

1. adapter rank sweep on `qwen_eval_corpus_v2.jsonl`,
2. dedicated rank-8 adapter save/reload proof,
3. full bf16, bitsandbytes 8-bit, and bitsandbytes 4-bit NF4 baseline comparison.

These runs measure whether the compressed adapter path is becoming competitive
with standard quantization, not just whether it trains under the 6GB target.

## Commands

```powershell
python examples\qwen_adapter_rank_sweep.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --ranks 4 8 16 --summary-json-out artifacts\rank_sweep_v2.json
```

```powershell
python examples\qwen_adapter_smoke.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --adapter-rank 8 --adapter-alpha 16 --adapter-save-out artifacts\best_adapter_r8.pt --json-out artifacts\adapter_r8_v2.json
```

```powershell
python examples\qwen_baseline_compare.py --corpus-jsonl benchmarks\qwen_eval_corpus_v2.jsonl --include-bitsandbytes-8bit --include-bnb-4bit --json-out artifacts\qwen_baseline_compare_v2_bnb.json
```

`artifacts\best_adapter_r8.pt` was created locally but is intentionally ignored
by Git via the repository's model-artifact ignore rules.

## Rank Sweep Results

Artifact: `artifacts/rank_sweep_v2.json`

| Rank | Adapter params | Best validation recovery | Validation generation score | Held-out token F1 | Held-out recall | Peak allocated VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 1,605,632 | 74.21% | 0.1228 | 0.0404 | 0.0541 | 1725.33 MB |
| 8 | 3,211,264 | 73.85% | 0.3076 | 0.0823 | 0.0811 | 1734.65 MB |
| 16 | 6,422,528 | 68.00% | 0.3258 | 0.1087 | 0.1360 | 1753.30 MB |

Rank 16 produced the highest lexical generation score but fell below the 70%
validation-recovery target. Rank 8 is the best balanced candidate from this
short sweep: similar recovery to rank 4, materially better generation score, and
much less validation loss regression than rank 16.

None of the adapter ranks produced useful answer quality. Outputs still contain
repeated filler, numeric fragments, and generic answer-shaped text.

## Rank-8 Save/Reload Proof

Artifact: `artifacts/adapter_r8_v2.json`

| Metric | Value |
| --- | ---: |
| Adapter count | 140 |
| Trainable adapter parameters | 3,211,264 |
| Source validation loss | 8.2362 |
| Validation recovery | 71.16% |
| Held-out token F1 | 0.1019 |
| Held-out expected-token recall | 0.0943 |
| Adapter reload loss | 8.2362 |
| Adapter reload delta | 0.0000 |
| Peak allocated VRAM | 2448.95 MB |

The save/reload path works: the adapter state reloads into a fresh compressed
model with zero measured loss delta on this proof. Peak VRAM is higher than a
normal adapter run because the proof loads a fresh model for reload validation.

## Baseline Comparison

Artifact: `artifacts/qwen_baseline_compare_v2_bnb.json`

| Model path | Status | Validation loss | Held-out token F1 | Held-out recall | Peak allocated VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| full-bfloat16 | ok | 5.8155 | 0.1805 | 0.2303 | 1273.15 MB |
| bitsandbytes-8bit | ok | 5.8359 | 0.2013 | 0.2595 | 1204.33 MB |
| bitsandbytes-4bit-nf4 | ok | 5.9023 | 0.1679 | 0.2186 | 967.23 MB |

The bitsandbytes paths both ran successfully in this environment. The old
`set_submodule` failure is no longer blocking this local proof.

8-bit was best by the current lexical generation score. 4-bit NF4 used the least
VRAM and still beat the compressed adapter path on validation loss and held-out
generation quality.

## Interpretation

The adapter path is mechanically useful but not competitive yet.

Proven in this run:

- adapter training stays well under 6GB,
- rank 8 is a reasonable next adapter target,
- adapter save/reload is exact on measured validation loss,
- bitsandbytes 8-bit and 4-bit baselines now run locally.

Not proven:

- compressed adapters do not yet produce useful held-out answers,
- compressed adapters do not beat standard quantization on quality,
- compressed adapters do not beat 4-bit NF4 on VRAM in this measurement.

Current honest conclusion:

> Project N's compressed-adapter Qwen path is a working research prototype, but
> standard bitsandbytes quantization is currently the stronger practical baseline
> on this corpus: lower loss, better generation quality, and lower or comparable
> VRAM.

## Next Decision

Do not run longer adapter training blindly. The next useful experiment should
change the objective or architecture:

1. try rank 8 with a lower learning rate and stricter generation early-stop,
2. test adapters only on selected projection families instead of all
   `attention_gate` modules,
3. add a stronger natural supervised dataset with held-out natural validation
   prompts,
4. compare against 4-bit NF4 as the baseline to beat, not full bf16.
