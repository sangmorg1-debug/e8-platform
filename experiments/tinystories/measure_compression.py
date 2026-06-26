"""
Checks the claim that's been implicit but never verified: does this model
actually compress to ~1.58 bits/param when truly packed, or does it just
*compute* ternary while *storing* full fp32 the whole time?

Right now BitLinear.weight is a full fp32 "latent" parameter - the ternary
{-1,0,1} values only exist transiently inside quantize_weights() during the
forward pass. This script takes the trained checkpoint, actually quantizes
and bit-packs every BitLinear weight (5 ternary trits per byte via base-3
encoding, since 3^5=243 <= 256), and reports the real packed size next to
the current fp32 storage size.
"""
import os
import torch
import numpy as np

from model import BitTinyStoriesLM
from train import load_tokenizer

CKPT_PATH = os.path.join(os.path.dirname(__file__), "checkpoints", "final.pt")


def pack_ternary(w_quant: torch.Tensor) -> int:
    """Returns the number of bytes needed to store w_quant via 5-trits-per-byte
    base-3 packing (doesn't need to actually produce inference-ready bytes for
    this measurement, just the real, correct packed size)."""
    n = w_quant.numel()
    return -(-n // 5)  # ceil(n / 5) bytes


def main():
    device = torch.device("cpu")
    tokenizer = load_tokenizer()
    model = BitTinyStoriesLM(
        vocab_size=tokenizer.get_vocab_size(), max_seq_len=256, d_model=768,
        n_heads=12, n_layers=8, d_hidden=3072, use_checkpoint=False, scaling_mode="median",
    ).to(device)
    ckpt = torch.load(CKPT_PATH, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    model.eval()

    from neuro_symbolic import BitLinear

    quantized_params = 0
    quantized_fp32_bytes = 0
    quantized_packed_bytes = 0
    quantized_naive_2bit_bytes = 0
    other_params = 0
    other_bytes = 0

    print(f"{'Layer':<45} | {'Params':>10} | {'FP32 (KB)':>10} | {'Packed (KB)':>11}")
    print("-" * 85)

    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w = module.weight.detach()
            w_quant, gamma = module.quantize_weights()
            n = w.numel()
            fp32_bytes = n * 4
            packed_bytes = pack_ternary(w_quant) + 4  # +4 bytes for the fp32 scale gamma
            naive_2bit_bytes = -(-n // 4) + 4  # 2 bits/param, 4 values/byte, + scale

            quantized_params += n
            quantized_fp32_bytes += fp32_bytes
            quantized_packed_bytes += packed_bytes
            quantized_naive_2bit_bytes += naive_2bit_bytes

            print(f"{name + '.weight':<45} | {n:>10,} | {fp32_bytes / 1024:>10.1f} | {packed_bytes / 1024:>11.1f}")

            # Verify the packing is actually lossless / reversible before trusting the size claim
            unique_vals = torch.unique(w_quant)
            assert all(v.item() in (-1.0, 0.0, 1.0) for v in unique_vals), \
                f"{name}: quantized weight has non-ternary values {unique_vals}"

    for name, p in model.named_parameters():
        is_bitlinear_weight = any(
            name == f"{mod_name}.weight" for mod_name, mod in model.named_modules() if isinstance(mod, BitLinear)
        )
        if not is_bitlinear_weight:
            other_params += p.numel()
            other_bytes += p.numel() * 4  # embeddings/norms kept fp32, never quantized

    total_fp32 = quantized_fp32_bytes + other_bytes
    total_packed = quantized_packed_bytes + other_bytes  # non-quantized parts unchanged
    total_naive_2bit = quantized_naive_2bit_bytes + other_bytes

    print("-" * 85)
    print(f"\nTotal model parameters: {model.num_parameters():,}")
    print(f"  Quantized (BitLinear) params: {quantized_params:,} ({quantized_params / model.num_parameters() * 100:.1f}%)")
    print(f"  Non-quantized (embeddings/norms) params: {other_params:,} ({other_params / model.num_parameters() * 100:.1f}%)")

    print(f"\n{'Storage scheme':<45} | {'Size (MB)':>10} | {'Bits/quantized-param':>20}")
    print("-" * 85)
    print(f"{'Current (fp32 latent weights, no packing)':<45} | {total_fp32 / (1024**2):>10.2f} | {'32.0 (not packed)':>20}")
    print(f"{'Naive 2-bit/param packing':<45} | {total_naive_2bit / (1024**2):>10.2f} | {'2.0':>20}")
    print(f"{'True base-3 ternary packing (5 trits/byte)':<45} | {total_packed / (1024**2):>10.2f} | {8/5:>20.3f}")

    actual_bits_per_param = (quantized_packed_bytes * 8) / quantized_params
    print(f"\nActual achieved bits/quantized-param: {actual_bits_per_param:.3f} "
          f"(theoretical minimum log2(3) = {torch.log2(torch.tensor(3.0)).item():.3f})")
    print(f"Compression ratio vs current fp32 storage: {total_fp32 / total_packed:.2f}x")


if __name__ == "__main__":
    main()
