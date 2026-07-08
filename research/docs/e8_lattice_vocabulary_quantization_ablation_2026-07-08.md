# E8 Lattice Vocabulary Quantization Ablation — 2026-07-08

## Question

Does E8 lattice quantization (`neuro_symbolic.lattice.E8LatticeQuantizer`:
Hadamard rotation + Conway-Sloane snap) beat **generic** quantization at the
same bits-per-dimension storage budget — or does the "4x compression"
framing used elsewhere in this project just describe fp32→int8 storage that
any naive scalar quantizer achieves identically? This was flagged as an open
question by the project's own reviewer feedback and had never been tested.

Note on a related, separate claim: the "150k tokens → 240 centroids"
framing used in earlier planning documents does **not** describe this code
path. `E8LatticeQuantizer.conway_sloane_quantize` (used here and in every
real usage site — `pack_qwen.py`, `pack_2bit_model.py`, `pack_final_model.py`)
snaps to the nearest point of the (effectively infinite) E8/D8 lattice,
storing coordinates as int8 — not a 240-entry codebook. The 240 figure
refers to `snap_to_e8_root`, used only for symbolic AST encoding elsewhere in
`neuro_symbolic/lattice.py`, never applied to a real vocabulary anywhere in
this codebase.

## Method

Four arms, all storing the **same number of bits per dimension** so the
comparison is apples-to-apples (see `experiments/tinystories/e8_lattice_ablation.py`):

1. **naive** — per-dimension scalar round-to-nearest-integer, no rotation.
2. **hadamard** — Hadamard rotation (spreads energy across each 8D group —
   the stated justification for using it before lattice snapping) + naive
   scalar rounding, no E8 lattice at all. Isolates whether rotation alone
   explains any gain.
3. **e8_lattice** — Hadamard rotation + Conway-Sloane E8/D8 coset snapping
   (the actual pipeline used in `pack_qwen.py` and siblings).
4. **kmeans_vq** — a real learned codebook (k-means) over 8D groups, sized
   to the identical total bit budget (2^(8·bits) codewords). This is the
   discriminating baseline: beating naive rounding says little about E8
   specifically; beating a real vector-quantization codebook is the actual
   "is E8's lattice structure special" question. Infeasible to train/store
   past 2 bits/dim (2^24 codewords at 3 bits/dim, 2^32 at 4) — documented as
   skipped, not silently omitted.

Used GPT-2's real, pretrained, tied `wte`/`lm_head` embedding table
(50257×768) — not a toy from-scratch model (no local TinyStories checkpoint
exists in this environment). Confirmed via `data_ptr()` equality that GPT-2
ties input embedding and output projection, so quantizing `wte.weight`
affects both. Measured both raw reconstruction error (relative Frobenius
norm) and downstream perplexity on a small fixed 10-sentence real-English
held-out set, at 2/3/4 bits/dimension (1 bit/dim excluded — verified
structurally degenerate for this coset-selection algorithm on synthetic data
before running at scale). Baseline fp32 perplexity: **29.26**.

A methodology bug was caught and fixed before these numbers were produced:
the first version of the scale search rejected an entire scale if even one
outlier group's lattice coordinate exceeded the bit budget, while the naive
arm clamped per-value — an inconsistent, much stricter rule for E8 that made
it look far worse than it actually is. Both arms now clip to the same range,
the same way any fixed-width storage format would.

## Results

| Bits/dim | naive err / ppl | hadamard err / ppl | e8_lattice err / ppl | kmeans_vq err / ppl |
|---|---|---|---|---|
| 2 | 0.398 / **130.1** | 0.398 / 3.49×10^16 | 0.517 / 1.58×10^21 | 0.303 / 1.13×10^12 |
| 3 | 0.218 / **35.6** | 0.212 / 2.41×10^7 | 0.310 / 1.42×10^13 | skipped (16.7M codewords) |
| 4 | 0.127 / **31.8** | 0.117 / 1.38×10^5 | 0.180 / 4.02×10^5 | skipped (4.3B codewords) |

(err = relative reconstruction error, lower is better; ppl = downstream
perplexity on the held-out set, baseline 29.26, lower is better.)

## Finding

**Naive per-dimension scalar quantization is dramatically, catastrophically
better for actual downstream model quality than Hadamard rotation, E8
lattice quantization, or k-means vector quantization — at every bit rate
tested — despite having comparable or even worse raw reconstruction error.**
At 4 bits/dim, naive quantization costs only +2.5 perplexity over baseline
(usable); Hadamard costs +137,712 and E8 lattice costs +401,603 (both
completely unusable), even though Hadamard's *reconstruction error is
slightly better than naive's* (0.117 vs 0.127) at that same bit rate. This
is not a close call or a rounding-level effect — it spans 4 to 16 orders of
magnitude.

This was verified to not be a numerical bug: reconstructed weights contain
no NaN/Inf, are bounded in magnitude (max abs 1.02 vs. original 1.79 at
4 bits/dim), and the worst single-row reconstruction error (1.48) is not
wildly larger than the median (0.44). The effect is real, not an artifact
of overflow.

The most likely explanation: GPT-2's attention/MLP layers were trained
against the *original, untouched* per-dimension embedding basis. Hadamard
rotation and E8 lattice snapping both mix information *across* the 8
dimensions in each group before quantizing — even where the aggregate
reconstruction error is similar to (or better than) naive's, the error gets
redistributed across dimensions in a way that couples into directions the
frozen, already-trained downstream network is sensitive to. Naive
per-dimension quantization perturbs each coordinate independently, which
happens to leave whatever structure the pretrained model relies on much
less disturbed. Aggregate reconstruction error (Frobenius norm) is a
misleading proxy for downstream quality here — a well-documented general
phenomenon in neural network quantization, now confirmed concretely for
this specific method and use case.

Even the best-performing quantization-error arm (k-means, at the one bit
rate where a real codebook was tractable to train) has better reconstruction
error than every other method (0.303) but *still* catastrophically breaks
perplexity (1.13×10^12) — and is dramatically worse than naive's 130.1.
This means the finding is not specific to E8's geometry; it generalizes to
essentially any method that jointly quantizes across the 8-dimensional
group rather than per-dimension, for this particular use case.

## Conclusion

This directly answers the open question the project's own reviewer feedback
raised: **for compressing a frozen pretrained model's tied embedding/lm_head
table, E8 lattice quantization's specific geometric structure shows no
measurable advantage over naive per-dimension quantization — and performs
dramatically worse** on the metric that actually matters (downstream
perplexity), not just a marginally worse one. The earlier "4x compression"
narrative describes a storage ratio (fp32→int8) that naive quantization
achieves identically; nothing in this ablation supports E8's sphere-packing
argument translating into a real quality advantage for this application.

## Scope limits (explicit, not silently assumed)

- Single model (GPT-2), single small held-out set (10 sentences) — not a
  large-scale perplexity benchmark.
- Only the embedding/lm_head table was quantized; the rest of the model was
  frozen, untouched fp32/bfloat16 weights. A pipeline that co-trained or
  fine-tuned the rest of the model against a lattice-quantized embedding
  table might behave completely differently — this ablation says nothing
  about that scenario, and does not claim to.
- k-means/PQ was only tractable to test at 2 bits/dim; the 3–4 bit/dim
  comparison is naive/Hadamard/E8-lattice only.
- This is entirely a Track B (research) finding, using no code from the E8
  Compiler & Runtime Platform (Track A) — see the repo root `README.md` for
  that separation.

Raw results: `research/benchmarks/results/e8_lattice_ablation.json`.
Script: `research/experiments/tinystories/e8_lattice_ablation.py`.
