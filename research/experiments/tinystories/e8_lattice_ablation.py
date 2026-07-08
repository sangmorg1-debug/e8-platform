"""
Real ablation answering the open question the project's own reviewer
feedback flagged and nobody had tested: does E8 lattice quantization
(Hadamard rotation + Conway-Sloane snap, from neuro_symbolic.lattice) beat
GENERIC quantization at the SAME bits-per-dimension budget, or does prior
work's "4x compression" framing just describe fp32->int8 storage that any
naive scalar quantizer would achieve identically?

Four arms, all storing the SAME number of bits per dimension so comparisons
are apples-to-apples:
  1. naive       -- per-dimension scalar round-to-nearest-integer, no rotation
  2. hadamard     -- Hadamard rotation (spreads energy across the 8D group,
                     the stated justification for using it before lattice
                     snapping) + naive scalar rounding, no E8 lattice at all.
                     Isolates whether the ROTATION alone explains any gain.
  3. e8_lattice   -- Hadamard rotation + Conway-Sloane E8/D8 coset snapping
                     (the actual neuro_symbolic.lattice.E8LatticeQuantizer
                     pipeline used in examples/pack_qwen.py and friends).
  4. kmeans_vq    -- a REAL learned codebook (k-means) over 8D groups, sized
                     to the identical total bit budget (2^(8*bits) codewords).
                     This is the discriminating baseline: beating naive
                     rounding says little; beating a real vector-quantization
                     codebook is the actual "is E8's lattice structure
                     special" question. Infeasible to train/store past a
                     few bits/dim (2^24 codewords at 3 bits/dim) -- that
                     intractability is itself part of the honest finding:
                     lattice quantizers need no stored/searched codebook at
                     all, which is the real practical case for using one,
                     separate from whether reconstruction error is better.

Uses a REAL pretrained model's embedding table (GPT-2's tied wte/lm_head,
50257 x 768) rather than training a toy model from scratch -- no local
TinyStories checkpoint exists in this environment. Measures both
reconstruction error and downstream perplexity on a small fixed real-English
held-out set (hardcoded, no network/dataset dependency) with the quantized
table swapped into a real copy of the model (GPT-2 ties wte/lm_head, so this
affects both the embedding lookup and the output projection -- confirmed by
inspecting data_ptr() equality before writing this script).

Run: PYTHONPATH=. python research/experiments/tinystories/e8_lattice_ablation.py
Writes research/benchmarks/results/e8_lattice_ablation.json (repo-relative),
plus prints progress to stdout.
"""
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans
from transformers import AutoModelForCausalLM, AutoTokenizer

from neuro_symbolic import E8LatticeQuantizer, hadamard_rotation

RESULTS_PATH = Path(__file__).resolve().parent.parent.parent / "benchmarks" / "results" / "e8_lattice_ablation.json"

GROUP_DIM = 8
BITS_TO_TEST = [2, 3, 4]  # 1 bit/dim is structurally degenerate for this coset-selection algorithm
# (both cosets collapse toward near-zero information at that resolution regardless of scale) -- verified
# on synthetic data before committing to the real run; not an interesting operating point either way.
KMEANS_MAX_BITS = 2  # 2^(8*3)=16.7M codewords is intractable to train/store; documented, not silently skipped

HELD_OUT_TEXTS = [
    "The quick brown fox jumps over the lazy dog near the river bank.",
    "Scientists discovered a new species of frog in the Amazon rainforest last year.",
    "The stock market fell sharply after the central bank raised interest rates.",
    "She opened the old wooden door and found a dusty library full of ancient books.",
    "Renewable energy sources like solar and wind power are becoming more affordable.",
    "The chef carefully seasoned the soup before serving it to the guests.",
    "Astronomers used the new telescope to observe a distant galaxy forming stars.",
    "The children played in the park until the sun began to set behind the hills.",
    "A sudden storm forced the sailors to return to the harbor before nightfall.",
    "The committee will vote on the new policy proposal next Tuesday afternoon.",
]


def level_bounds_for_bits(bits: int):
    # Asymmetric signed-integer range giving exactly 2**bits distinct levels
    # (e.g. bits=1 -> {-1, 0}, bits=2 -> {-2,-1,0,1}, bits=8 -> int8's -128..127).
    # A naive symmetric [-level_max, level_max] range degenerates to a single
    # level (zero information) at bits=1 -- caught before running this at scale.
    return -(2 ** (bits - 1)), 2 ** (bits - 1) - 1


def naive_quantize(x: torch.Tensor, scale: float, level_bounds):
    lo, hi = level_bounds
    coords = torch.clamp(torch.round(x / scale), lo, hi)
    return coords * scale, coords


def e8_quantize(x_rot: torch.Tensor, scale: float, quantizer: E8LatticeQuantizer, level_bounds):
    # Conway-Sloane snapping has no built-in range limit -- it snaps to
    # whichever lattice point is nearest, unconditionally. To fit a fixed bit
    # budget (exactly like naive_quantize's clamp), outlier coordinates are
    # clipped to the target range rather than left unbounded. Earlier version
    # of this script rejected the ENTIRE scale if even one outlier group
    # exceeded the range -- an inconsistent, much stricter rule than
    # naive_quantize's per-value clamp, which made E8 look far worse than it
    # actually is. Both arms must use the same rule for the comparison to
    # mean anything.
    lo, hi = level_bounds
    lattice_points = quantizer.conway_sloane_quantize(x_rot / scale)
    doubled = torch.clamp((lattice_points * 2).round(), lo, hi)
    return (doubled / 2) * scale, doubled


def relative_error(reconstructed: torch.Tensor, original: torch.Tensor) -> float:
    return ((reconstructed - original).norm() / original.norm()).item()


def search_scale_naive(x: torch.Tensor, level_bounds, scales):
    best = None
    for scale in scales:
        recon, _coords = naive_quantize(x, scale, level_bounds)
        err = relative_error(recon, x)
        if best is None or err < best[0]:
            best = (err, scale, recon)
    return best


def search_scale_e8(x_rot: torch.Tensor, level_bounds, quantizer: E8LatticeQuantizer, scales):
    best = None
    for scale in scales:
        recon_rot, _doubled = e8_quantize(x_rot, scale, quantizer, level_bounds)
        err = relative_error(recon_rot, x_rot)
        if best is None or err < best[0]:
            best = (err, scale, recon_rot)
    return best


def kmeans_quantize(x: torch.Tensor, n_codewords: int, seed: int = 0):
    x_np = x.view(-1, GROUP_DIM).cpu().numpy()
    train_sample = x_np if x_np.shape[0] <= 200_000 else x_np[
        np.random.RandomState(seed).choice(x_np.shape[0], 200_000, replace=False)
    ]
    km = MiniBatchKMeans(n_clusters=n_codewords, random_state=seed, batch_size=4096, n_init=3, max_iter=100)
    km.fit(train_sample)
    labels = km.predict(x_np)
    recon_np = km.cluster_centers_[labels]
    recon = torch.tensor(recon_np, dtype=x.dtype, device=x.device).view(x.shape)
    return recon


@torch.no_grad()
def measure_perplexity(model, tokenizer, texts, device) -> float:
    model.eval()
    total_nll, total_tokens = 0.0, 0
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        if ids.shape[1] < 2:
            continue
        out = model(ids, labels=ids)
        n_tokens = ids.shape[1] - 1
        total_nll += out.loss.item() * n_tokens
        total_tokens += n_tokens
    return float(torch.exp(torch.tensor(total_nll / total_tokens)))


def run():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    base_model = AutoModelForCausalLM.from_pretrained("gpt2").to(device)
    base_model.eval()

    emb = base_model.transformer.wte.weight.detach().clone()
    vocab, d_model = emb.shape
    n_groups = d_model // GROUP_DIM
    print(f"GPT-2 embedding table: vocab={vocab} d_model={d_model} groups/vector={n_groups}")

    x = emb.view(vocab, n_groups, GROUP_DIM)
    x_rot = hadamard_rotation(x)
    quantizer = E8LatticeQuantizer(device=device)

    baseline_ppl = measure_perplexity(base_model, tokenizer, HELD_OUT_TEXTS, device)
    print(f"Baseline (fp32 embeddings) perplexity on held-out set: {baseline_ppl:.3f}\n")

    scale_grid = np.geomspace(0.0005, 3.0, 60).tolist()

    results = {
        "model": "gpt2",
        "vocab_size": vocab,
        "d_model": d_model,
        "group_dim": GROUP_DIM,
        "held_out_texts": len(HELD_OUT_TEXTS),
        "baseline_fp32_perplexity": baseline_ppl,
        "bits": {},
    }

    for bits in BITS_TO_TEST:
        level_bounds = level_bounds_for_bits(bits)
        print(f"=== {bits} bit(s)/dimension (level_bounds={level_bounds}) ===")
        bit_result = {}

        t0 = time.perf_counter()
        naive_best = search_scale_naive(x, level_bounds, scale_grid)
        naive_err, naive_scale, naive_recon = naive_best
        naive_recon_full = naive_recon.view(vocab, d_model)
        print(f"  naive: rel_err={naive_err:.4f} scale={naive_scale} ({time.perf_counter()-t0:.1f}s)")

        t0 = time.perf_counter()
        had_best = search_scale_naive(x_rot, level_bounds, scale_grid)
        had_err_rot, had_scale, had_recon_rot = had_best
        had_recon_full = hadamard_rotation(had_recon_rot).view(vocab, d_model)
        had_err = relative_error(had_recon_full, emb)
        print(f"  hadamard: rel_err={had_err:.4f} scale={had_scale} ({time.perf_counter()-t0:.1f}s)")

        t0 = time.perf_counter()
        e8_best = search_scale_e8(x_rot, level_bounds, quantizer, scale_grid)
        e8_err_rot, e8_scale, e8_recon_rot = e8_best
        e8_recon_full = hadamard_rotation(e8_recon_rot).view(vocab, d_model)
        e8_err = relative_error(e8_recon_full, emb)
        print(f"  e8_lattice: rel_err={e8_err:.4f} scale={e8_scale} ({time.perf_counter()-t0:.1f}s)")

        bit_result["naive"] = {"relative_error": naive_err, "scale": naive_scale}
        bit_result["hadamard"] = {"relative_error": had_err, "scale": had_scale}
        bit_result["e8_lattice"] = {"relative_error": e8_err, "scale": e8_scale}

        arms_recon = {"naive": naive_recon_full, "hadamard": had_recon_full, "e8_lattice": e8_recon_full}

        if bits <= KMEANS_MAX_BITS:
            n_codewords = 2 ** (GROUP_DIM * bits)
            t0 = time.perf_counter()
            kmeans_recon_groups = kmeans_quantize(x, n_codewords)
            kmeans_recon_full = kmeans_recon_groups.view(vocab, d_model)
            kmeans_err = relative_error(kmeans_recon_full, emb)
            print(f"  kmeans_vq ({n_codewords} codewords): rel_err={kmeans_err:.4f} ({time.perf_counter()-t0:.1f}s)")
            bit_result["kmeans_vq"] = {"relative_error": kmeans_err, "n_codewords": n_codewords}
            arms_recon["kmeans_vq"] = kmeans_recon_full
        else:
            n_codewords = 2 ** (GROUP_DIM * bits)
            print(f"  kmeans_vq: SKIPPED -- {n_codewords:,} codewords is intractable to train/store at this bit rate")
            bit_result["kmeans_vq"] = {"skipped": True, "reason": f"{n_codewords} codewords intractable"}

        for arm_name, recon in arms_recon.items():
            eval_model = copy.deepcopy(base_model)
            with torch.no_grad():
                eval_model.transformer.wte.weight.copy_(recon)
            ppl = measure_perplexity(eval_model, tokenizer, HELD_OUT_TEXTS, device)
            bit_result[arm_name]["perplexity"] = ppl
            bit_result[arm_name]["perplexity_delta_vs_baseline"] = ppl - baseline_ppl
            print(f"    {arm_name} perplexity: {ppl:.3f} (delta {ppl - baseline_ppl:+.3f})")
            del eval_model

        results["bits"][str(bits)] = bit_result
        print()

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(f"Results written to {RESULTS_PATH}")


if __name__ == "__main__":
    run()
