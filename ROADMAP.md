# Roadmap: Neuro-Symbolic E8 Spatial Computing Framework

Every gate below is anchored to a number we actually measured, not an aspirational claim. Where a phase is "done," the test/benchmark that proves it is named so the claim stays checkable.

**Scope correction (2026-06-21):** Phases 1-4 below validated the stack by
grafting `BitLinear` onto an *already-pretrained* Qwen3-0.6B (a post-training
quantization problem). That work was genuinely useful - it found and fixed
real bugs (`apply_rmsnorm`, the `BlockCyclingOptimizer` eviction bug) and
validated infrastructure at real architectural scale - but it was the wrong
framing. **The original point of this repo was to train a fresh BitNet-style
ternary model from scratch**, not retrofit quantization onto an existing
model. See the "From-scratch training" section at the end of this document
for the actual goal's result. Phases 1-4 remain valid infrastructure
validation; they are not superseded, just correctly scoped as a different
(and secondary) problem.

## Target model: Qwen3-0.6B (Phases 1-4 only - see scope correction above)

Picked over Qwen3-1.7B and Gemma 4 E2B (web search, 2026-06-20): dense, plain
transformer architecture (no MoE, no Per-Layer Embeddings like Gemma 4),
Apache 2.0, ~1.2GB FP16 footprint - comfortable headroom in 6GB for
fine-tuning experiments without fighting the model's own size on top of
whatever our stack adds. Qwen3-1.7B is the explicit escalation path in
Phase 3 if 0.6B turns out too small to stress the claims that matter.

**Verified architecture** (research artifact, cross-checked against config.json
citations and independently recalled details; see `research_prompt.md`):
28 hidden layers, hidden_size=1024, intermediate_size=3072 (SwiGLU/silu),
vocab_size=151,936, GQA with 16 query heads / 8 KV heads, head_dim=128
(decoupled from hidden_size/num_heads - a real Qwen3 quirk), RoPE theta=1e6,
RMSNorm eps=1e-6. Distinctive feature: independent `q_norm`/`k_norm` RMSNorm
applied to Q/K projections *before* RoPE - this pre-stabilizes activation
outliers and should make ternary conversion easier than on architectures
without it. 0.6B total / 0.44B non-embedding params implies a single tied
embedding/lm_head table (~155M params), not separate ones.
Linear module names to target for swap: `q_proj`, `k_proj`, `v_proj`,
`o_proj`, `gate_proj`, `up_proj`, `down_proj`.

---

## Phase 0 - Foundation (DONE)

- Optimizers: BAdam, BREAD, QGaLore, StochasticAdamW, BlockCyclingOptimizer.
- BitLinear + RMSNorm, with optional activation checkpointing.
- E8 lattice quantization (Conway-Sloane), Weyl/Coxeter resonance folding,
  16-symbol collision-free symbolic encoding (MultiE8 + identity-scoped reflection).
- Triton kernels for fused linear-CE and RMSNorm (fixed from a 2000x
  regression down to ~5x slower than baseline at toy scale).
- SLERP/TIES/DARE merge utilities (unit-tested in isolation only).
- **Gate passed:** 31/31 tests green; end-to-end real-data validation on
  BANKING77 (toy 2-layer transformer) reaching 77.08% accuracy with the
  old per-parameter optimizer scheme, 66.55% with real block-cycling.

Known open question carried forward: block-cycling costs real accuracy
(~11pp at 3 epochs / 20-batch rotation) and its memory benefit doesn't show
up until the model is large enough that optimizer state, not activations,
dominates VRAM. Phase 3 is where that gets resolved at real scale.

---

## Phase 1 - Real-model integration gate

**Goal:** Load actual Qwen3-0.6B pretrained weights, swap target `nn.Linear`
layers (`q_proj`/`k_proj`/`v_proj`/`o_proj`/`gate_proj`/`up_proj`/`down_proj`)
for `BitLinear`, run a forward pass.

**Topological exclusion (from the BitDistill/OneBit literature - apply this,
don't reinvent it):** never quantize the token embedding table or the
`lm_head` projection. For Qwen3-0.6B these appear to be the same tied matrix
(see architecture note above), so this is one exclusion, not two.

**Gate (must pass before any fine-tuning):**

- With `lambda_t=0` (fully continuous, no quantization), `BitLinear`'s output
  must match the original `nn.Linear` output within float tolerance - this
  is the regression backstop proving the swap didn't silently break anything.
- With `lambda_t` ramped toward 1, perplexity on a small held-out real-text
  sample must stay finite and non-degenerate (not NaN, not random-token garbage).

**If this fails:** stop here. Nothing downstream is worth doing on a model
that doesn't even forward-pass correctly.

**Result (DONE, 2026-06-20, `examples/qwen_integration.py`):** Gate 1 initially
FAILED with a max logit diff of 22.1 - root-caused (not guessed) to `BitLinear`'s
mandatory internal pre-projection `RMSNorm`, which Qwen3's bare `q_proj`/etc.
never had (Qwen3 already normalizes via `input_layernorm`/`q_norm`/`k_norm`).
Confirmed by isolating one real layer's input: `RMSNorm(x) @ W^T` matched the
full `BitLinear` output exactly (diff 0.0), while `x @ W^T` vs `RMSNorm(x) @ W^T`
differed by 20.37 - fully explaining the gap. **Fix:** added `apply_rmsnorm`
flag to `BitLinear` (default True, preserves from-scratch BitNet use case and
all existing tests); set `False` when grafting onto an already-normalized
pretrained model. After the fix: **Gate 1 PASS (diff 0.00e+00)**.
Gate 2 (perplexity at high lambda) was originally mis-scoped - it tested
zero-shot full quantization quality, which the BitDistill/OneBit literature
already predicts will catastrophically collapse without fine-tuning (confirmed:
perplexity exploded from 29.91 at lambda=0 to ~1.9M at lambda=1, zero training).
Re-scoped to what Phase 1 actually needs (numerical stability, no NaN/Inf at
any point on the schedule) - **Gate 2 PASS**. Quality recovery at lambda=1
is correctly Phase 2's job, confirmed below.

---

## Phase 2 - Real fine-tuning gate

**Goal:** Fine-tune the BitLinear-swapped Qwen3-0.6B on a real task end to
end, using the full optimizer stack, within a 6GB VRAM budget at a realistic
batch size/sequence length.

**Gate:**

- Peak VRAM stays under 6GB at the chosen batch/seq config.
- Fine-tuned model beats a no-fine-tune frozen baseline by a meaningful,
  pre-agreed margin on the task metric (not just "loss went down").
- Run both the old per-parameter optimizer scheme and `BlockCyclingOptimizer`
  with rotation, and report the accuracy/memory trade-off honestly - same
  comparison we already did on the toy model, now on weights that matter.

**Methodology reference (BitDistill, cited late-2025 paper - moderately
confident, not independently verified beyond the research artifact):** don't
naively RoundClip pretrained weights straight to ternary. Their pipeline is
(1) insert Sub-LayerNorm before attention/FFN outputs, (2) a continual
pretraining warmup *before* freezing to ternary, (3) attention-pattern
distillation from the FP16 original. Reported result: parity with FP16 on
classification/summarization benchmarks for 0.6B-4B dense models. **Soft/unconfirmed
detail, don't design the gate threshold around it:** the claim that ~20% of
training steps spent on a full-precision warmup schedule prevents loss spikes
was attributed only to "broader 2025 literature" with no specific citation -
treat as a starting guess to tune, not an established number.

**Result (DONE, 2026-06-20, `examples/qwen_finetune.py`, WikiText-2, 40 steps,
batch=2, seq=128):**

| Configuration | Perplexity | Peak VRAM |
| --- | --- | --- |
| Frozen, lambda=0 (reference, no quant) | 50.33 | - |
| Frozen, lambda=1, zero-shot (no fine-tune) | 5,070,730 | - |
| Fine-tuned, OLD per-parameter scheme | 28,240.60 | **8,806 MB** |
| Fine-tuned, BlockCyclingOptimizer (rotation) | 2,683,753 | **5,538 MB** |

VRAM gate: **old scheme overflows the 6GB budget** (confirmed - this is the
real, scale-dependent crossover predicted back in the original toy-model
scaling work); block-cycling fits. This is the robust finding here, since it
doesn't depend on training duration.

Quality numbers need a caveat, not a verdict: 40 steps x batch 2 x seq 128 is
~10K tokens, against BitDistill's reported 10-billion-token warmup phase -
nowhere near enough budget for real recovery from either scheme. Worse, with
28 blocks and `ROTATE_EVERY_N_STEPS=2`, each block averaged *under one full
rotation* across the whole run - not a fair test of block-cycling's rotation
schedule. The much larger quality gap here than in the BANKING77 toy-model
result (which used a far more favorable 3-blocks/20-batch-rotation ratio) is
likely dominated by this confound, not a clean signal that block-cycling
trains worse on real weights. Re-run with a realistic step budget and
rotation schedule before treating the quality column as conclusive.

**Re-run (DONE, 2026-06-20, same script, `use_checkpoint=True` enabled,
120 steps, rotation every 3 steps -> ~4 real active turns per block instead
of under 1):**

| Configuration | Perplexity | Peak VRAM | Wall-clock |
| --- | --- | --- | --- |
| Fine-tuned, OLD per-parameter scheme | 11,998.72 | 7,118 MB | 2,328s |
| Fine-tuned, BlockCyclingOptimizer (rotation) | **3,388.87** | **3,862 MB** | **103s** |

This reverses the under-powered 40-step result: given a fair rotation budget,
block-cycling wins on quality (3.5x lower perplexity), memory (fits under 6GB;
old scheme still doesn't, even with checkpointing), and wall-clock time (22x
faster - old scheme's VRAM overflow forces it into slow shared GPU memory).
Plausible mechanism: the old scheme gives all 196 weight tensors independent,
uncoordinated full Adam with no shared structure, which can thrash in a deep,
quantization-noisy network; `BlockCyclingOptimizer`'s actual BREAD-style
landscape correction (one block gets deep Adam, everything else gets a small
coordinated signSGD nudge from real gradients) is closer to what the literature
describes and may be more stable by design, not just cheaper. **Caveat: single
run, no fixed seed/repeated trials - trust the direction, not the exact magnitude.**

---

## Phase 3 - Memory-bound scaling validation at real depth

**Goal:** Re-run the `scaling_test.py`-style depth/VRAM sweep, but on Qwen3-0.6B's
actual layer count (28 layers, verified - corrected from an earlier guess of 24)
instead of a synthetic `BitLinear` stack.

**Gate:**

- Quantify whether `BlockCyclingOptimizer` + checkpointing produces a
  *measurable* VRAM win at this real depth, the way it did on the synthetic
  64-layer sweep (2.87x growth vs baseline's 1.83x, after checkpointing).
- If optimizer-state savings still don't show up at 0.6B's depth, escalate
  to Qwen3-1.7B before concluding the technique isn't worth its accuracy cost.
- Decision point: is the accuracy/memory trade from Phase 2 worth it at this
  model size, or should production fine-tuning just use plain AdamW within
  the 6GB budget and reserve block-cycling for a size where it's actually needed?

**Open item before relying on this for the rotation-schedule fix:** a real,
verified Feb-2026 paper, LCSB (arXiv 2602.13073), claims a fix for exactly our
problem (frozen blocks stall less thanks to residual-detachment + momentum
decay, 1.40x speedup with <2% quality loss) - but it's framed as block-coordinate
descent *on the LoRA parameter space*, not full-parameter weights like our
`BlockCyclingOptimizer`. Needs resolving whether the mechanism transfers to
full-parameter block-cycling before adopting it, not just because the numbers
look good. (Still unresolved - not addressed in this pass.)

**Result (DONE, 2026-06-20, `benchmarks/qwen_scaling_test.py`, real Qwen3
layer shapes constructed directly from config at each depth - not loaded-then-
truncated, which would have polluted the measurement with a constant ~2.3GB
checkpoint-load spike; caught and fixed during this run):**

| n_layers | Old scheme (MB) | Block-cycling (MB) |
| --- | --- | --- |
| 2 | 1,078 | 1,060 |
| 8 | 2,165 | 1,508 |
| 28 (real depth) | **5,791** | **2,998** |

Growth 2->28 layers: old scheme 5.37x, block-cycling 2.83x. At Qwen3-0.6B's
real depth, old scheme sits at 5,791MB - just barely inside the 6,144MB
budget with almost no headroom (and Phase 2's full fine-tuning run, with a
real causal-LM loss over the full 151,936 vocab on top, pushed the same old
scheme to 8,806MB, over budget) - while block-cycling sits at roughly half,
2,998MB. **Decision point resolved:** the optimizer-state savings are real
and substantial at this model's actual size; this is no longer invisible
the way it was on the toy 2-layer model. Worth the accuracy trade-off
question from Phase 2, with a fairer step budget/rotation schedule than
this pass used.

---

## Phase 4 - Triton kernels at real vocab size

**Goal:** Re-tune and re-measure the Triton fused-CE/RMSNorm kernels against
Qwen3's real tokenizer vocabulary (~151K), not the toy 5,000-word vocab used
so far - block-size choices and the V-parallelism fix were only validated
at toy scale.

**Gate:** Triton path must not regress training throughput by more than 2x
vs the PyTorch fallback at real vocab size. (Toy-scale result was ~5x slower
than baseline - that number might not hold at 30x the vocabulary.)

**Starting point instead of re-deriving block sizes from scratch (Liger
Kernel's actual source constants, moderately confident from the research
artifact):** `BLOCK_SIZE = min(triton.next_power_of_2(V), 64 * 1024)`, plus
a sequence-chunking scheme keyed off `inc_factor = ceil(V / H)` and
`chunk_size = ceil(BT / inc_factor)` to bound transient activation memory to
`BT * H` regardless of vocab size. Use these as the first thing to try, not
the loop-serialized design our own kernel had before the V-parallelism fix.

**Result (DONE, 2026-06-20, `benchmarks/triton_real_vocab.py`, V=151,936,
D=1,024, real Qwen3-0.6B dimensions):** Correctness confirmed exact (loss
diff 0.0, grad diffs 0.0 vs the PyTorch fallback). Throughput: Triton
551.48 ms/iter vs PyTorch fallback 404.59 ms/iter - **1.36x, well inside the
2x gate**. **Gate PASS.** The existing block sizes (`BLOCK_SIZE_V=128`,
`BLOCK_SIZE_D=64`), originally tuned only at the toy V=5,000 scale, held up
fine at 30x the vocabulary without needing the Liger Kernel-derived
re-tuning above. That re-tuning remains a worthwhile optional follow-up
(1.36x is a pass, not necessarily a ceiling) but isn't required to clear
this gate.

---

## Phase 5 - Merge utilities, real checkpoints

**Goal:** Run SLERP and DARE-TIES on two actually-fine-tuned Qwen3-0.6B
checkpoints from Phase 2 (e.g., two different rotation schedules), not
synthetic tensors.

**Gate:** Merged model produces coherent (non-garbage) output and the merge
algorithm choice (SLERP vs DARE-TIES) is decided by measured task performance,
not by which one sounds more elegant.

---

## Phase 6 - Symbolic E8 AST encoding (exploratory, non-blocking)

The 16-symbol collision-free encoder works as a standalone proof of concept,
but has no demonstrated connection to the model-training pipeline above it.
Revisit only after Phases 1-4 land; don't let this compete for priority
against gates that are actually blocking real-model validation.

---

## Research provenance

Phases 1-4 above were updated from a research artifact produced against
`research_prompt.md` and independently spot-checked (2026-06-20). One
fabrication was caught and excluded: an alternate expansion of "BREAD" as
"Branched Rollouts and Expert Anchors for Densified rewards" has no
supporting source and is semantically unrelated (RL terminology) to the real
paper - only "Accelerating Block Coordinate Descent for LLM Finetuning via
Landscape Correction" (NeurIPS 2025) is confirmed. Everything else folded in
above (Qwen3-0.6B architecture, BitDistill/OneBit, Liger Kernel constants,
LCSB) was verified against independent recall or a direct follow-up search
before being treated as load-bearing.

---

## From-scratch training (the actual original goal) - DONE, 2026-06-21

Code: `experiments/tinystories/` (`model.py`, `train.py`, `train_tokenizer.py`).

**Research applied before building (current best-practice search, 2026-06-21):**

- TinyStories literature: even ~30M-param fp16 models (6 layers, dim 384)
  produce coherent simple narrative text, using a **restricted ~8-10K token
  vocabulary**, not a full 50K+ BPE vocab.
- BitNet b1.58 Reloaded (small-model finding): ternary networks have
  **roughly half the effective capacity** of fp16 at small scale - need
  ~2x the hidden size to match. Also: **median-based** quantization scaling
  measurably improves small-network stability over the original mean-based
  AbsMean scheme - added as a new `scaling_mode` option on `BitLinear`
  (`mean` default preserves all prior behavior/tests; `median` used here).

**Design (sized up ~1.5-2x from the fp16 TinyStories reference per the
capacity finding above):** 8-layer decoder-only transformer, d_model=768,
12 heads, FFN hidden=3072, max_seq_len=256, 69.5M parameters. Every linear
projection - attention q/k/v/o, FFN, **and the final lm_head** - is ternary
`BitLinear` (`apply_rmsnorm=True`, the correct default for from-scratch
training, unlike the Qwen3-grafting case in Phases 1-4). Custom 8,192-vocab
BPE tokenizer trained directly on TinyStories. Dynamic lambda ramp (0->1
over the first 500 steps, then fully ternary for the rest of training).
AdamW (not `BlockCyclingOptimizer` - Phase 3 already established that needs
a much larger model/rotation budget to pay off; irrelevant at this size).

**Lightning.ai (tried per request, not used):** credentials and SDK access
confirmed working (the Windows CLI is broken - `simple_term_menu` requires
`termios` - but the SDK works directly), an idle `scratch-studio` was found,
but starting it failed: `insufficient balance to start the cloud space`.
Fell back to the local GTX 1660 Ti, which had comfortable headroom anyway.

**A real bug, found and fixed mid-run (systematic-debugging process):**
the first training attempt crashed with a genuine CUDA OOM after ~97 minutes
(step ~1200) despite stable allocation patterns - root cause was allocator
fragmentation from gradient checkpointing's constant allocate/free cycles
combined with too-tight VRAM headroom (batch=24 leaving <1GB margin).
PyTorch's first-recommended fix, `expandable_segments`, is **not supported
on Windows** (confirmed directly: "expandable_segments not supported on
this platform") - switched to the older `max_split_size_mb` knob, added
periodic `empty_cache()`, reduced batch size to 16, and added proper
checkpoint resume (preserving the step counter, since lambda was already
correctly at 1.0 and resuming with a schedule reset would have ramped
quantization back down - verified the resumed checkpoint's generation
matched the pre-crash log exactly before trusting it). The fix held for
the full remaining 2-hour run with no further crashes, and ran *faster*
than before (~2,246 tokens/sec vs ~1,347).

**Result:** 3,205 total steps, ~3.5 hours combined training time, final
validation perplexity **14.01**, peak VRAM **2,972 MB** (comfortable in
the 6GB budget). Final greedy sample:

> "Once upon a time, there was a little girl named Lily. She loved to play
> outside in the sunshine. One day, she saw a big cloud in the sky. She
> wanted to go inside and see what was on the sky. Lily asked her mom, 'Can
> I go inside?' Her mom said, 'Yes, but be careful. The storm is too far
> away.' Lily was sad and said, 'I want to go inside and see the storm.
> It's too dark and the storm is too dark and the [repeats]"

Grammatically coherent throughout, consistent character/dialogue, a real
narrative arc - with a repetition loop at the end. Follow-up sampling
confirmed the repetition is a **greedy-decoding artifact, not a model
limitation**: temperature=0.8/top-k=40 sampling on the same checkpoint
produced more varied continuations without the loop, at the cost of some
character-name drift over longer generations (a known small-LM limitation,
not specific to ternary weights).

**This is the actual validated answer to the project's original question:**
a ternary (1.58-bit) BitNet-style model - including the output head, not
just the body - can be trained from scratch to produce coherent simple
English narrative, entirely on a single 6GB consumer GPU, in a few hours.

### Continuation run (2026-06-21): a second real bug, found and fixed

Asked to continue training longer from the checkpoint above. The resume
appeared to hang (no crash, no traceback) - diagnosed properly rather than
guessed: GPU utilization had dropped to 0% while the process kept burning
CPU, and system RAM had fallen to **487MB free out of 16GB**. This was not
a VRAM problem (the first hypothesis) - root cause was `build_token_stream`
accumulating all 468M token ids into a **plain Python list** before
converting to a tensor. CPython int objects carry ~28+ bytes of overhead
each, so that list alone cost 13GB+ transiently, and CPython's allocator
doesn't reliably return freed arena memory to the OS, so the bloat persisted
for the rest of the process's life and eventually starved the system.
Confirmed by killing the process and watching free memory jump from 487MB
to 7.3GB instantly.

**Fix:** rewrote tokenization to accumulate into `uint16` numpy arrays per
batch (vocab=8,192 fits easily) with one final concatenation, instead of
extending one giant Python list - peak memory for the data structure itself
dropped from 13GB+ to roughly 1-2GB. Verified correctness on a subset
(identical decoded text, only +33.5MB RSS) before relaunching.

**Result after the fix, 3 more hours (batch_size reduced to 12 per request
as extra margin, though RAM - not VRAM - was the actual bottleneck):**
8,427 total steps, final validation perplexity **9.11** (down from 14.01),
peak VRAM only 2,534 MB. Final sample is a complete, well-formed story with
no repetition loop this time:

> "Once upon a time, there was a little girl named Lily. She loved to play
> with her toys and her favorite toy. One day, Lily's mom asked her to help
> her clean the toy. Lily was very happy and said, 'Okay, mommy!' Lily and
> her mom went to the store and bought some toys. Lily was so happy and
> said, 'Thank you, Mommy! I love playing with my toy car!' Her mom smiled
> and said, 'You're welcome, Lily. You're such a good helper.'"

Perplexity was still dropping steadily at the end (9.31 -> 9.61 -> 9.11
across the last few evals) - further continued training would likely
improve it further.

### Compression verification (2026-06-21): does it actually pack to 1.58 bits?

Until this check, the project had verified the model *trains* with ternary
computation and *produces coherent text* - but never verified it actually
*compresses* the way the whole point of BitNet promises. `BitLinear.weight`
is stored as a full fp32 "latent" parameter; the ternary {-1,0,1} values
only existed transiently inside `quantize_weights()` during forward passes,
never as packed storage. Checked directly: `experiments/tinystories/measure_compression.py`
quantizes every trained `BitLinear` weight, verifies losslessly that every
value is genuinely in {-1,0,1} (passed for all 49 layers), and packs them
5 trits/byte via base-3 encoding (3^5=243 <= 256).

| Storage scheme | Size | Bits/quantized-param |
| --- | --- | --- |
| Current (fp32 latent, unpacked) | 264.97 MB | 32.0 |
| Naive 2-bit/param packing | 39.97 MB | 2.0 |
| True base-3 ternary packing | **36.97 MB** | **1.600** |

90.6% of parameters are in quantized `BitLinear` layers; the rest
(embeddings/norms, correctly never quantized) stay fp32. Achieved 1.600
bits/param is within 1% of the theoretical minimum (log2(3) = 1.585) -
**a real 7.17x compression** vs the current unpacked storage. This is the
first concrete confirmation that the compression half of the project's
premise - not just the "trains successfully" half - actually holds.

**Stronger verification, requested directly: does inference actually work
from the compressed bytes, not just a size calculation?** Added real
`pack_ternary`/`unpack_ternary` utilities to `neuro_symbolic/quantization.py`
(base-3, 5 trits/byte) plus a `frozen` mode on `BitLinear`
(`load_frozen_weight`) that bypasses `quantize_weights()` entirely and uses
a precomputed effective weight directly. `experiments/tinystories/test_compressed_inference.py`
builds a second copy of the trained model, packs every `BitLinear` layer to
real uint8 bytes, **discards the quantized tensors**, unpacks fresh from
only those bytes (12.00 MB total for all 49 layers), and runs both models
on 5 prompts with multi-token autoregressive generation.

**Result: all 5 completions are byte-for-byte identical between the live
model and the one rebuilt purely from 12MB of packed bytes.** This is
stronger evidence than the size calculation alone - it proves the packed
representation is a fully functioning model, including the autoregressive
sampling loop, not just numerically-equivalent-looking values. Unit tests
added for the pack/unpack round-trip (exact equality, several sizes
including non-multiples of 5) and the frozen-forward-matches-live-forward
property (35/35 tests passing project-wide).

### On-disk export/load workflow (2026-06-21) - DONE

`experiments/tinystories/pack_export.py`: `save_packed_model()` writes a real
file containing only packed ternary bytes + per-layer scales + the
non-quantized params (embeddings/norms) + architecture config - no fp32
`BitLinear` latent weights. `load_packed_model()` reconstructs a fully
working model from that file alone.

**Result:** packed artifact is **37.00 MB** on disk (12.00 MB quantized +
24.97 MB non-quantized), versus the original training checkpoint's 795.02 MB
(which includes optimizer state) - **21.49x smaller**. Verified by actually
discarding the in-memory model, reloading purely from the saved file, and
generating - output matches prior generations from this prompt exactly.

---

## Phase 5 - Merge utilities, real checkpoints - DONE (negative result)

Trained a second, genuinely independent model (`checkpoints_variant2/`):
different random seed, `scaling_mode="mean"` instead of `median` (this also
closes the never-verified mean-vs-median ablation from Phase 2 - mean
scaling reached perplexity 21.89 vs median's 9.11 at a similar step count,
supporting the BitNet b1.58 Reloaded paper's claim, though not as a
perfectly isolated single-variable test since batch-size history also
differed). `experiments/tinystories/phase5_merge.py` ran SLERP and DARE-TIES
on the two real checkpoints via `out_of_core_merge`.

**Result: both merge methods made things worse, not better - and this is
the expected, correct outcome, not a bug.** SLERP catastrophically destroyed
the model (perplexity 482.88, pure repetitive gibberish output). DARE-TIES
was less catastrophic but still worse than either source model alone
(31.34 vs main's 6.56 and variant2's 16.38 on this eval set). SLERP/TIES/DARE
assume the models being merged share a common ancestor (e.g. different
fine-tunes of the same pretrained base), so their weight spaces are aligned
dimension-for-dimension. Two models trained independently from scratch with
different random seeds have no such alignment - neuron 47 in one model has
no relationship to neuron 47 in the other, so interpolating between them is
close to interpolating noise. **Conclusion: these merge utilities are
correctly implemented (verified via unit tests on synthetic tensors back in
Phase 0) and behave exactly as the literature predicts on real checkpoints -
they are simply the wrong tool for merging independently-trained-from-scratch
models. They would need a shared-ancestor scenario (e.g. two fine-tunes
branching from the same base checkpoint) to be useful.**

---

## Phase 6 - Symbolic E8 AST encoding -> real connection found, DONE

The 16-symbol collision-free encoder (Phase 0) had no demonstrated
connection to the model-training pipeline. Found one: `BitLinear`'s ternary
quantization only covers attention/FFN/`lm_head` projections (90.6% of
params); the token embedding table is the largest remaining non-quantized
piece (6.29M of 6.55M non-quantized params). Tested whether E8 lattice
quantization (Hadamard rotation to spread energy, then Conway-Sloane
quantize - exactly the pipeline the original research report described)
can compress it too.

**Method (`experiments/tinystories/e8_embedding_quantization.py`):** swept
quantization scale on the *real* trained embedding table (not a synthetic
approximation - real embeddings have std=0.107, far from the 0.02 init
value, which matters for picking a scale). Best scale (0.01) gives 2.42%
relative reconstruction error while fitting in int8 storage (max coordinate
124).

**Result:** swapping the E8-quantized embedding table into the real model
produced **identical validation perplexity (6.56 = 6.56) and an identical
greedy-decoded sample** versus the original fp32 embeddings - confirmed the
quantization genuinely changed values (2.42% relative error, not a no-op)
before trusting the "no difference" result. Embedding storage: fp32 24.00 MB
-> E8-quantized int8 6.00 MB, **4.00x compression with no measurable quality
cost** on this evaluation. Combined with the 90.6%-of-params ternary
compression already verified, this gives a real path to compress
essentially the whole model, not just the BitLinear-covered majority.

---

## Phase 5 follow-up (2026-06-21): merge utilities under the *intended* conditions

Phase 5 above correctly showed SLERP/TIES fail when merging independently-
from-scratch-trained models. The natural follow-up: do they work under the
conditions they're actually designed for - models sharing a common ancestor?

**Setup:** forked `checkpoints/final.pt` (step 8427) into two checkpoints
with *identical* weights and optimizer state, then trained each for 45 more
minutes with a different seed (`checkpoints_branchA`, `checkpoints_branchB`),
where divergence comes only from data-shuffling order. Both converged to
nearly identical perplexity (5.19 each on this eval set), as predicted going in.

**A real bug found and fixed along the way:** the first merge attempt
produced **NaN perplexity** for both SLERP and a new `scale_aware_slerp`
variant (see below), despite a coherent-looking generated sample. Root-caused
properly rather than guessed: traced the NaN to exactly 233 `token_emb.weight`
rows (rare/unused BPE tokens neither branch ever updated, so branch A and B's
rows were bit-identical, dot=1.0 exactly) plus 1 `pos_emb.weight` row. The bug:
`slerp()`'s collinearity fallback checked `dot.mean()` as a single **global**
scalar across the whole weight matrix - with enough other rows genuinely
diverged, the global mean dropped below the 0.9995 threshold, so the spherical
formula got applied even to the dot=1 rows, where theta=0 and sin(theta)=0
give 0/0 = NaN. **Fixed in `neuro_symbolic/merge.py`:** the lerp/spherical
choice is now made per-row via `torch.where`, not a single Python `if` on the
batch mean. Added regression tests reproducing the exact failure (a batch
with both identical and diverged rows in the same tensor) for both `slerp`
and `scale_aware_slerp` - 40/40 tests passing.

**`scale_aware_slerp` (new, in `neuro_symbolic/merge.py`):** while
investigating, inspected a published merge tool of the user's own
(`dfrokido/lora-oct-slerp` on HF Spaces) framed as "Octonion SLERP." Traced
through its actual numeric code: **the octonion-algebra framing changes
nothing about the interpolated output** - its own docstring admits `oct_slerp`
"is the same formula as SLERP," and its "holo_loss = 0, not a heuristic, a
provable guarantee" claim is a tautology (`a * conj(a) = |a|^2 = 1` is a
general identity of normed division algebras, true for any unit vector,
not evidence of correct merging). The one genuinely useful idea buried in
the same code - decomposing each row into (unit direction, magnitude),
SLERPing the direction and linearly interpolating the magnitude separately -
is real and worth having, since plain `slerp()` blends direction-derived
coefficients with un-normalized original vectors, leaving the result's
magnitude only well-defined when the two input norms already match. Ported
that part (only) as `scale_aware_slerp`, without the octonion-multiplication
verification theater.

**Result, after the bug fix (`phase5_shared_ancestor_merge.py`):**

| Method | Perplexity | vs. both branches alone (5.19) |
| --- | --- | --- |
| Branch A alone | 5.19 | - |
| Branch B alone | 5.19 | - |
| SLERP | **5.02** | better than both |
| scale_aware_slerp | **5.02** | better than both |
| DARE-TIES | 5.24 | worse than both |

SLERP-family merging on shared-ancestor checkpoints genuinely **beats both
individual branches** - the real "model soup" regularization effect the
literature describes, confirming the merge utilities are correctly
implemented and were simply being misapplied in the original Phase 5 test,
not broken. `scale_aware_slerp` matched plain SLERP exactly here (the two
branches' weight norms stayed close after only 45 minutes of divergence, so
the magnitude-ambiguity it fixes didn't bite this time - it would matter
more with longer/larger divergence). DARE-TIES's trim+sign-election approach
was mildly counterproductive at this small a divergence, where many tiny
deltas are closer to noise than signal.

---

## Repetition-detection auxiliary head: a negative result, and the actual fix (2026-06-21)

Direct prompt evaluation of `merged_slerp.pt` (the 5.02-perplexity model
above) surfaced a specific failure mode under **greedy** decoding: verbatim
phrase loops (`"danced and danced and danced and danced"`,
`"I'm here to help you. I'm here to help you."`, `"win the race"` repeated
three times) and entity self-reference confusion (`"the little robot ...
asked the little robot for help"`, `"Bubbles ... asked Bubbles if they
wanted to play"`).

**Attempted fix: train it out of the weights.** Added a small auxiliary
classifier head (`model.py`'s `repetition_head`, a single `Linear(768, 1)`
on top of the shared backbone) trained jointly with the main LM loss via
free self-supervised labels (`compute_repetition_labels`: did this token
already appear in the last 20 positions?), discarded at inference time - the
idea being that the gradient signal would reshape the backbone's
representations to better track recency. Fine-tuned `checkpoints_branchA`
and `checkpoints_branchB` for 45 minutes each with `aux_loss_weight=0.1`,
then SLERP-merged the results (`checkpoints_reasoning_merge/merged_slerp.pt`).

**Result: regression, not improvement.** Perplexity rose from 5.02 to
**5.42**, and re-running the same 20 prompts showed the auxiliary head did
not fix the target failure mode - `#15` and `#20` still showed the same
self-reference loops, and a new artifact appeared at `#18` (drifting into an
unrelated second story). The honest root cause, found by reading the actual
training logs rather than re-running more variants: the fine-tune script's
LR schedule ramped to a peak of 1.5e-3 - **3x the original training LR** -
and was applied to an already-converged model. Validation perplexity rose
5.19 -> 6.05/6.14 *during* the fine-tune itself, before any merging happened.
This is a "restarted high-LR training disrupted a converged model" result,
not evidence that the auxiliary-head idea itself doesn't work - that
question remains genuinely untested. Abandoned rather than re-run with a
gentler LR, because a cheaper fix existed (next paragraph) and the standing
instruction was to pick a direction and finalize once an approach stops
paying off, not iterate indefinitely.

**Actual fix: it was the decoder, not the weights.** Re-ran the original
`merged_slerp.pt` (perplexity 5.02, untouched) with repetition penalty
(1.3) + temperature (0.7) + top-p (0.9) sampling instead of greedy argmax -
zero retraining. Every verbatim phrase-loop artifact disappeared (`#2`,
`#3`, `#8`, `#12`, `#17`, `#19` all clean). The entity self-reference cases
improved substantially (`#15`: "the robot and they all played together",
no longer a "the little robot ... the little robot" loop) though not
perfectly eliminated (`#20` still drifts into unrelated character names
under sampling - a different, milder artifact, possibly TinyStories
training-data bleed from Disney-character-named stories rather than a
recency-tracking failure). **This is now the default decoding strategy in
`score_model.py`.** Lesson: a model defect and a decoding-algorithm defect
can produce visually identical symptoms (repeated text); the cheapest
discriminating test is re-running the *same* weights under a different
decoding strategy before reaching for retraining.

**Final state:** `checkpoints_merge_tmp2/merged_slerp.pt` (perplexity 5.02)
remains the best validated checkpoint, now paired with sampling-based
decoding in `score_model.py` as the usable, prompt-tested end state for this
project's from-scratch ternary TinyStories model.

---

## Final consolidation (2026-06-21): both compressions, on the actual best checkpoint

The ternary `BitLinear` packing (compression-verification section above) and
the E8 lattice embedding quantization (Phase 6) had each only ever been
verified independently, and both on the original single-seed
`checkpoints/final.pt` - never together, and never on `merged_slerp.pt`,
which is the actual best-validated model (perplexity 5.02, beats either
shared-ancestor branch alone). `experiments/tinystories/pack_final_model.py`
applies both to `merged_slerp.pt` in one artifact: ternary-pack all 49
`BitLinear` layers (lossless, base-3, 5 trits/byte) and E8-quantize the
token embedding table (lossy, Hadamard rotation + Conway-Sloane lattice
quantize, scale swept fresh for this checkpoint's actual embedding
statistics rather than reusing Phase 6's value - best scale came out the
same, 0.01, relative error 2.39% vs Phase 6's 2.42% on the other checkpoint).

**Result:** `checkpoints_merge_tmp2/merged_slerp.pt` (265.01 MB model-only
state dict) -> `final_packed_model.pt` (**19.01 MB**: 12.00 MB ternary +
6.00 MB E8 embedding + 0.97 MB remaining fp32 params) - **13.94x smaller**,
reloadable in a fresh process from that file alone with no access to the
original checkpoint.

**Honest verification, not just a size claim:** generated 5 completions
from the live in-memory model using the validated sampling decode
(repetition penalty + temperature + top-p, fixed seeds), then re-generated
the same 5 prompts with the same seeds from the disk-only reload. Only
**1/5 matched byte-for-byte** - a real, expected difference from the
all-lossless ternary-only test earlier in this document (which matched
5/5 under greedy decoding). Root cause, not a bug: the E8 embedding
quantization is lossy (2.39% relative error), and sampling decode amplifies
small logit perturbations into different sampled tokens at divergence
points, where greedy argmax often doesn't change pick. Both reloaded
completions remained grammatically coherent on-topic stories - the
divergence is a generation-diversity shift from the lossy embedding
compression, not degeneration. **Trade-off, stated plainly:** ternary
packing is exactly reproducible; E8 embedding compression buys an extra
4x on the embedding table (24 MB -> 6 MB) at the cost of exact
reproducibility under sampling (though not under greedy decoding, per
Phase 6's original test). This is the final on-disk deliverable for the
project.

---

## Eval methodology correction (2026-06-21): every perplexity number above used an easy subset

Root-caused while investigating a Colab-trained checkpoint that looked
suspiciously better than expected (4.72 perplexity at a point in training
where the trajectory should have been ~7). Traced it back, not guessed:
forced the Triton RMSNorm kernel off to rule out a code-path mismatch (no
change - ruled out), diffed the Colab notebook's vendored model code
character-for-character against `model.py`/`quantization.py` (identical -
ruled out), then tested perplexity sensitivity to *which* validation data
was used. That was it: every perplexity number anywhere in this document
was computed on `val_chunks = chunk_ids(val_ids, 256)[:80]` from only the
**first 2,000** validation examples (`train.py`'s original design - meant
as a cheap mid-training progress check, never intended as the final metric).

| Checkpoint | First-80-chunks ppl (as reported above) | Full validation set ppl (18.3-18.4K chunks) |
| --- | --- | --- |
| `merged_slerp.pt` (the local "best" checkpoint) | 5.02 | **6.72** |
| Colab single-seed run, final (7,198 steps) | n/a (not previously reported this way) | **6.31** |

The first-2,000-examples slice is measurably easier than the corpus at
large (confirmed directly: a *different* 2,000-example slice scores 5.70,
and the gap closes further as more data is included). **This does not
invalidate the relative comparisons already drawn from it** (e.g. "SLERP
merge beats both source branches," "median scaling beats mean scaling") -
those were apples-to-apples on the same subset both times. It does mean
**no absolute perplexity number in this document above this section should
be read as the true generalization perplexity** - all of them are
optimistic relative to the full validation set by roughly 25-35%.

**Practical consequence surfaced by this fix:** on the only true
apples-to-apples full-validation-set comparison available, the **Colab
single-seed run (6.31) currently beats the local shared-ancestor SLERP
merge (6.72)** - reversing which checkpoint looks "best" versus the
small-subset numbers above. The original branch checkpoints used to derive
`merged_slerp.pt` (`checkpoints_branchA/B`) were deleted as part of a disk
cleanup before this was caught, so the "does SLERP still beat the
individual branches on the full set" question can no longer be re-verified
directly - only the merged artifact and its full-set number (6.72) survive.

**Going forward:** evaluate on the full validation set, not the `[:80]`
slice. The small slice remains fine for a cheap *mid-training* progress
signal (which is all it was ever designed for) but should never be the
basis for a final comparison between checkpoints again.
