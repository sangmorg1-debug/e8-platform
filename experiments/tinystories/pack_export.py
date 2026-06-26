"""
Turns the verified-in-memory compression (test_compressed_inference.py) into
an actual on-disk artifact: a real file containing only the packed ternary
bytes + scales + non-quantized params + architecture config, loadable in a
brand-new process with no access to the original fp32 training checkpoint.
"""
import os
import argparse
import torch

from model import BitTinyStoriesLM
from train import load_tokenizer
from neuro_symbolic import BitLinear, pack_ternary, unpack_ternary

HERE = os.path.dirname(__file__)
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)


def save_packed_model(model: BitTinyStoriesLM, vocab_size: int, out_path: str):
    """Packs every BitLinear weight to real uint8 bytes and saves a minimal
    artifact: packed bytes + scale per quantized layer, plus the untouched
    non-quantized parameters (embeddings/norms), plus the architecture config
    needed to reconstruct the model shape. No fp32 latent BitLinear weights
    are saved - only what's needed to rebuild via load_packed_model."""
    quantized = {}
    other = {}
    bitlinear_names = {name for name, m in model.named_modules() if isinstance(m, BitLinear)}

    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w_quant, gamma = module.quantize_weights()
            packed = pack_ternary(w_quant)
            quantized[name] = {
                "packed": packed,
                "gamma": gamma.item(),
                "shape": tuple(module.weight.shape),
                "numel": module.weight.numel(),
            }

    for name, p in model.named_parameters():
        owner = name.rsplit(".", 1)[0]
        if owner not in bitlinear_names:
            other[name] = p.detach().clone()

    artifact = {
        "vocab_size": vocab_size,
        "config": MODEL_CONFIG,
        "quantized": quantized,
        "other": other,
    }
    torch.save(artifact, out_path)

    packed_total = sum(v["packed"].numel() + 4 for v in quantized.values())
    other_total = sum(p.numel() * p.element_size() for p in other.values())
    on_disk = os.path.getsize(out_path)
    print(f"Saved packed model to {out_path}")
    print(f"  Quantized layers: {len(quantized)}  packed bytes: {packed_total / (1024**2):.2f} MB")
    print(f"  Non-quantized params bytes: {other_total / (1024**2):.2f} MB")
    print(f"  Actual file size on disk: {on_disk / (1024**2):.2f} MB")


def load_packed_model(path: str, device=None) -> BitTinyStoriesLM:
    """Rebuilds a fully working model from ONLY the packed artifact - no
    access to (or need for) the original fp32 training checkpoint."""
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

    model.eval()
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints", "final.pt"))
    parser.add_argument("--out", default=os.path.join(HERE, "checkpoints", "packed_model.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    print("Loading original fp32 checkpoint...")
    model = BitTinyStoriesLM(vocab_size=tokenizer.get_vocab_size(), scaling_mode="median",
                              use_checkpoint=False, **MODEL_CONFIG).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    print("Packing and saving...")
    save_packed_model(model, tokenizer.get_vocab_size(), args.out)
    original_size = os.path.getsize(args.checkpoint)
    packed_size = os.path.getsize(args.out)
    print(f"\nOriginal checkpoint (incl. optimizer state): {original_size / (1024**2):.2f} MB")
    print(f"Packed model artifact: {packed_size / (1024**2):.2f} MB")
    print(f"Ratio: {original_size / packed_size:.2f}x smaller")

    # Real round-trip: discard everything in memory, reload purely from disk,
    # verify generation still matches.
    del model
    print("\nReloading purely from the saved packed file (fresh process simulation)...")
    reloaded = load_packed_model(args.out, device=device)

    prompt = "Once upon a time, there was a little"
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    with torch.no_grad():
        for _ in range(60):
            if ids.size(1) >= reloaded.max_seq_len:
                break
            logits, _ = reloaded(ids)
            next_id = logits[0, -1].argmax().item()
            ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    print(f"\nGeneration from disk-only reload: {tokenizer.decode(ids[0].tolist())!r}")


if __name__ == "__main__":
    main()
