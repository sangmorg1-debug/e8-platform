"""
The actual test of the compression claim: build a model that runs purely
from the real packed/compressed representation (real bytes, real unpack),
not the fp32 latent training weights, and have it complete a list of real
prompts - proving the compressed weights are a fully working model, not
just a size calculation.
"""
import os
import torch

from model import BitTinyStoriesLM
from train import load_tokenizer
from neuro_symbolic import BitLinear, pack_ternary, unpack_ternary

CKPT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "final.pt")

PROMPTS = [
    "Once upon a time, there was a little",
    "Tom and Sara went to the",
    "The sun was shining and the birds were",
    "One day, a small dog named Max",
    "In the forest, there lived a",
]


def build_model(tokenizer, device):
    return BitTinyStoriesLM(
        vocab_size=tokenizer.get_vocab_size(), max_seq_len=256, d_model=768,
        n_heads=12, n_layers=8, d_hidden=3072, use_checkpoint=False, scaling_mode="median",
    ).to(device)


def freeze_from_real_packed_bytes(model: BitTinyStoriesLM) -> dict:
    """For every BitLinear layer: quantize, pack to real uint8 bytes, throw
    away the quantized tensor, unpack from those exact bytes, and load the
    reconstructed weight as the layer's only usable weight. Returns size stats."""
    total_packed_bytes = 0
    n_layers = 0
    for module in model.modules():
        if isinstance(module, BitLinear):
            w_quant, gamma = module.quantize_weights()
            packed = pack_ternary(w_quant)               # the real, compact byte buffer
            total_packed_bytes += packed.numel() + 4      # +4 bytes for the fp32 gamma scalar
            del w_quant                                    # prove we don't need the unpacked tensor kept around

            unpacked = unpack_ternary(packed, module.weight.numel())  # reconstructed ONLY from packed bytes
            effective_weight = (unpacked * gamma).view(module.weight.shape)
            module.load_frozen_weight(effective_weight)
            n_layers += 1
    return {"packed_bytes": total_packed_bytes, "n_layers": n_layers}


@torch.no_grad()
def generate(model, tokenizer, device, prompt, max_new=60):
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    for _ in range(max_new):
        if ids.size(1) >= model.max_seq_len:
            break
        logits, _ = model(ids)
        next_id = logits[0, -1].argmax().item()
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    return tokenizer.decode(ids[0].tolist())


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)

    print("Building reference model (live quantize_weights() forward path)...")
    ref_model = build_model(tokenizer, device)
    ref_model.load_state_dict(ckpt["model"])
    ref_model.eval()

    print("Building compressed model (frozen weights reconstructed ONLY from packed bytes)...")
    packed_model = build_model(tokenizer, device)
    packed_model.load_state_dict(ckpt["model"])
    stats = freeze_from_real_packed_bytes(packed_model)
    packed_model.eval()

    print(f"\nPacked {stats['n_layers']} BitLinear layers into {stats['packed_bytes'] / (1024**2):.2f} MB "
          f"of real ternary-packed bytes.\n")

    print("=" * 90)
    print("PROMPT COMPLETIONS: reference (live) vs compressed (packed-bytes-only) model")
    print("=" * 90)
    all_match = True
    for prompt in PROMPTS:
        ref_text = generate(ref_model, tokenizer, device, prompt)
        packed_text = generate(packed_model, tokenizer, device, prompt)
        match = ref_text == packed_text
        all_match = all_match and match
        print(f"\nPROMPT: {prompt!r}")
        print(f"  reference: {ref_text!r}")
        print(f"  compressed:{packed_text!r}")
        print(f"  IDENTICAL: {match}")

    print("\n" + "=" * 90)
    print(f"ALL {len(PROMPTS)} PROMPTS IDENTICAL BETWEEN LIVE AND PACKED-BYTES-ONLY MODEL: {all_match}")
    print("=" * 90)


if __name__ == "__main__":
    main()
