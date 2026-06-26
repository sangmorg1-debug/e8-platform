"""
Phase 6: a genuine connection between the E8 lattice work (neuro_symbolic.lattice,
previously only validated on a 16-symbol toy vocabulary, never touching a real
trained model) and the actual TinyStories model. BitLinear's ternary
quantization only covers attention/FFN/lm_head projections (90.6% of params,
per ROADMAP.md's compression section) - the token embedding table is the
largest piece of the remaining 9.4%, kept fp32. This tests whether E8 lattice
quantization (Hadamard rotation + Conway-Sloane quantize, exactly the
pipeline the original research report described for activation quantization)
can compress the embedding table too, and at what quality cost.
"""
import os
import torch
from datasets import load_dataset

from neuro_symbolic import E8LatticeQuantizer, hadamard_rotation
from model import BitTinyStoriesLM
from train import load_tokenizer, evaluate, build_token_stream, chunk_ids, generate_sample

MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)

GROUP_DIM = 8


def quantize_embedding_table(emb_weight: torch.Tensor, scale: float, quantizer: E8LatticeQuantizer):
    """
    Splits each embedding vector into groups of 8 dims, Hadamard-rotates each
    group (spreads energy so outlier dimensions don't dominate the lattice
    rounding - the exact justification from the original research report),
    quantizes to the E8 lattice, and reconstructs. Returns the reconstructed
    fp32 table plus the integer lattice coordinates actually needed for
    storage (post Hadamard rotation, pre-rotation-back).
    """
    vocab, d_model = emb_weight.shape
    assert d_model % GROUP_DIM == 0
    n_groups = d_model // GROUP_DIM

    x = emb_weight.detach().view(vocab, n_groups, GROUP_DIM) / scale
    x_rot = hadamard_rotation(x)
    lattice_points = quantizer.conway_sloane_quantize(x_rot)  # integer or half-integer coords

    # Hadamard matrices are self-inverse once normalized (H @ H = I), so
    # rotating back is just applying the same transform again.
    x_reconstructed_rot = lattice_points
    x_reconstructed = hadamard_rotation(x_reconstructed_rot)
    reconstructed = (x_reconstructed * scale).view(vocab, d_model)

    return reconstructed, lattice_points


def storage_size_bytes(lattice_points: torch.Tensor) -> int:
    """Coset-1 points are integers; coset-2 points are half-integers - multiply
    by 2 to store as integers either way. Reports the size if stored as int8
    (a real, simple, byte-aligned format - not the theoretical minimum, but a
    genuine, usable one without needing custom bit-packing)."""
    doubled = (lattice_points * 2).round()
    max_abs = doubled.abs().max().item()
    assert max_abs <= 127, f"lattice coordinates too large for int8 storage: max abs = {max_abs}"
    return lattice_points.numel()  # 1 byte/coordinate as int8


def find_best_scale(emb_weight: torch.Tensor, quantizer: E8LatticeQuantizer, scales):
    best_scale, best_err = None, float("inf")
    print(f"{'scale':>8} | {'relative_error':>15} | {'max |int8 coord|':>17}")
    for scale in scales:
        recon, points = quantize_embedding_table(emb_weight, scale, quantizer)
        rel_err = ((recon - emb_weight).norm() / emb_weight.norm()).item()
        max_coord = (points * 2).round().abs().max().item()
        fits_int8 = max_coord <= 127
        print(f"{scale:>8.4f} | {rel_err:>15.4f} | {max_coord:>17.0f}{'' if fits_int8 else '  OVERFLOW'}")
        if fits_int8 and rel_err < best_err:
            best_scale, best_err = scale, rel_err
    return best_scale, best_err


def main():
    quantizer = E8LatticeQuantizer()

    print("Loading REAL trained embedding table (not a synthetic approximation)...")
    ckpt = torch.load(os.path.join(os.path.dirname(__file__), "checkpoints", "final.pt"),
                       map_location="cpu", weights_only=False)
    emb = ckpt["model"]["token_emb.weight"]
    print(f"shape={tuple(emb.shape)}  std={emb.std().item():.4f}  max_abs={emb.abs().max().item():.4f}\n")

    print("Scale sweep on the real embedding table:")
    best_scale, best_err = find_best_scale(emb, quantizer, [0.004, 0.006, 0.008, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20])
    print(f"\nBest scale: {best_scale} (relative error {best_err:.4f})")

    # --- Real model-quality evaluation: does swapping in the E8-quantized
    # embedding table actually hurt generation/perplexity, and by how much? ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    print("\nBuilding eval set...")
    ds = load_dataset("roneneldan/TinyStories")
    val_ids = build_token_stream(tokenizer, ds["validation"]["text"][:2000])
    val_chunks = chunk_ids(val_ids, 256)[:80]

    print("\n=== Baseline: original fp32 embeddings ===")
    model = BitTinyStoriesLM(vocab_size=tokenizer.get_vocab_size(), scaling_mode="median",
                              use_checkpoint=False, **MODEL_CONFIG).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    baseline_ppl = evaluate(model, val_chunks, device)
    baseline_sample = generate_sample(model, tokenizer, device)
    print(f"Perplexity: {baseline_ppl:.2f}")
    print(f"Sample: {baseline_sample!r}")

    print(f"\n=== E8-quantized embeddings (scale={best_scale}, int8-storable) ===")
    quantizer_gpu = E8LatticeQuantizer(device=device)
    recon, lattice_points = quantize_embedding_table(emb.to(device), best_scale, quantizer_gpu)
    with torch.no_grad():
        model.token_emb.weight.copy_(recon)
    quant_ppl = evaluate(model, val_chunks, device)
    quant_sample = generate_sample(model, tokenizer, device)
    print(f"Perplexity: {quant_ppl:.2f}  (baseline was {baseline_ppl:.2f})")
    print(f"Sample: {quant_sample!r}")

    storage_bytes = storage_size_bytes(lattice_points)
    fp32_bytes = emb.numel() * 4
    print(f"\nEmbedding table storage: fp32={fp32_bytes / (1024**2):.2f} MB  "
          f"E8-quantized (int8)={storage_bytes / (1024**2):.2f} MB  "
          f"ratio={fp32_bytes / storage_bytes:.2f}x")


if __name__ == "__main__":
    main()
