"""
Consolidates the two previously-separate compression verifications - ternary
BitLinear packing (pack_export.py, verified on checkpoints/final.pt) and E8
lattice embedding quantization (e8_embedding_quantization.py, also verified
on checkpoints/final.pt) - onto the actual best model
(checkpoints_merge_tmp2/merged_slerp.pt, perplexity 5.02 from the
shared-ancestor SLERP merge), which had only ever been tested with each
compression technique in isolation, never together, and never on this
specific checkpoint. This is the final on-disk artifact for the project.
"""
import os
import argparse
import torch

from model import BitTinyStoriesLM
from train import load_tokenizer
from neuro_symbolic import BitLinear, pack_ternary, unpack_ternary, E8LatticeQuantizer, hadamard_rotation
from e8_embedding_quantization import find_best_scale, quantize_embedding_table, storage_size_bytes
from score_model import generate as sample_generate

HERE = os.path.dirname(__file__)
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)


def save_final_packed_model(model: BitTinyStoriesLM, vocab_size: int, out_path: str, device):
    bitlinear_names = {name for name, m in model.named_modules() if isinstance(m, BitLinear)}

    quantized = {}
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w_quant, gamma = module.quantize_weights()
            quantized[name] = {
                "packed": pack_ternary(w_quant),
                "gamma": gamma.item(),
                "shape": tuple(module.weight.shape),
                "numel": module.weight.numel(),
            }

    quantizer = E8LatticeQuantizer(device=device)
    emb = model.token_emb.weight.detach()
    print("\nFinding best E8 quantization scale for this checkpoint's embedding table...")
    best_scale, best_err = find_best_scale(
        emb, quantizer, [0.004, 0.006, 0.008, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20])
    print(f"Best scale: {best_scale} (relative error {best_err:.4f})")
    _, lattice_points = quantize_embedding_table(emb, best_scale, quantizer)
    emb_storage_bytes = storage_size_bytes(lattice_points)

    other = {}
    for name, p in model.named_parameters():
        owner = name.rsplit(".", 1)[0]
        if owner in bitlinear_names or name == "token_emb.weight":
            continue
        other[name] = p.detach().clone()

    artifact = {
        "vocab_size": vocab_size,
        "config": MODEL_CONFIG,
        "quantized": quantized,
        "embedding": {
            "lattice_points": (lattice_points * 2).round().to(torch.int8),
            "scale": best_scale,
        },
        "other": other,
    }
    torch.save(artifact, out_path)

    packed_total = sum(v["packed"].numel() + 4 for v in quantized.values())
    other_total = sum(p.numel() * p.element_size() for p in other.values())
    on_disk = os.path.getsize(out_path)
    print(f"\nSaved final packed model to {out_path}")
    print(f"  BitLinear layers packed (ternary): {len(quantized)}  bytes: {packed_total / (1024**2):.2f} MB")
    print(f"  Embedding table (E8-quantized int8): {emb_storage_bytes / (1024**2):.2f} MB")
    print(f"  Remaining non-quantized params (pos_emb, norms): {other_total / (1024**2):.2f} MB")
    print(f"  Actual file size on disk: {on_disk / (1024**2):.2f} MB")


def load_final_packed_model(path: str, device=None) -> BitTinyStoriesLM:
    device = device or torch.device("cpu")
    artifact = torch.load(path, map_location=device, weights_only=False)

    model = BitTinyStoriesLM(vocab_size=artifact["vocab_size"], scaling_mode="median",
                              use_checkpoint=False, **artifact["config"]).to(device)

    state = model.state_dict()
    for name, tensor in artifact["other"].items():
        state[name].copy_(tensor)

    modules_by_name = dict(model.named_modules())
    for name, entry in artifact["quantized"].items():
        module = modules_by_name[name]
        unpacked = unpack_ternary(entry["packed"], entry["numel"])
        effective_weight = (unpacked * entry["gamma"]).view(entry["shape"])
        module.load_frozen_weight(effective_weight)

    emb_entry = artifact["embedding"]
    lattice_points = emb_entry["lattice_points"].to(device).float() / 2.0
    scale = emb_entry["scale"]
    reconstructed_rot = lattice_points.view(lattice_points.size(0), -1, 8)
    reconstructed = hadamard_rotation(reconstructed_rot) * scale
    with torch.no_grad():
        model.token_emb.weight.copy_(reconstructed.view_as(model.token_emb.weight))

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints_merge_tmp2", "merged_slerp.pt"))
    parser.add_argument("--out", default=os.path.join(HERE, "checkpoints_merge_tmp2", "final_packed_model.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    print("Loading best validated checkpoint (merged_slerp.pt, perplexity 5.02)...")
    model = BitTinyStoriesLM(vocab_size=tokenizer.get_vocab_size(), scaling_mode="median",
                              use_checkpoint=False, **MODEL_CONFIG).to(device)
    sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert all("repetition_head" in k for k in missing), missing
    assert not unexpected, unexpected
    model.eval()

    prompts = [
        "Once upon a time, there was a little",
        "The little robot wanted to make a friend, so it",
        "Grandma told a story about a magic seed that",
        "Deep in the ocean, a curious fish named Bubbles",
        "On her birthday, Emma wished for",
    ]
    print("\nGenerating reference completions from the live in-memory model (sampling decode, fixed seeds)...")
    reference = [sample_generate(model, tokenizer, device, p, seed=i) for i, p in enumerate(prompts)]
    for p, r in zip(prompts, reference):
        print(f"  {r!r}")

    print("\nPacking and saving combined ternary + E8-embedding artifact...")
    save_final_packed_model(model, tokenizer.get_vocab_size(), args.out, device)

    original_size = os.path.getsize(args.checkpoint)
    packed_size = os.path.getsize(args.out)
    print(f"\nOriginal merged_slerp.pt (model-only state dict): {original_size / (1024**2):.2f} MB")
    print(f"Final packed artifact: {packed_size / (1024**2):.2f} MB")
    print(f"Ratio: {original_size / packed_size:.2f}x smaller")

    del model
    print("\nReloading purely from the saved packed file (fresh process simulation)...")
    reloaded = load_final_packed_model(args.out, device=device)

    print("\nRe-generating from the disk-only reload with the SAME seeds:")
    match_count = 0
    for i, p in enumerate(prompts):
        text = sample_generate(reloaded, tokenizer, device, p, seed=i)
        print(f"  {text!r}")
        if text == reference[i]:
            match_count += 1
    print(f"\n{match_count}/{len(prompts)} completions byte-for-byte identical to the live model.")


if __name__ == "__main__":
    main()
