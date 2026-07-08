"""
Consolidates 2-bit weight packing and E8 embedding quantization
onto the SimpleWiki BitWikiLM model, demonstrating true on-the-fly packed GPU inference.
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import BitWikiLM
from train import load_tokenizer
from neuro_symbolic import BitLinear, pack_2bit, unpack_2bit, E8LatticeQuantizer, hadamard_rotation
from neuro_symbolic.kernels import FusedPacked2BitLinear

HERE = os.path.dirname(__file__)
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)
GROUP_DIM = 8

def quantize_embedding_table(emb_weight: torch.Tensor, scale: float, quantizer: E8LatticeQuantizer):
    vocab, d_model = emb_weight.shape
    assert d_model % GROUP_DIM == 0
    n_groups = d_model // GROUP_DIM

    x = emb_weight.detach().view(vocab, n_groups, GROUP_DIM) / scale
    x_rot = hadamard_rotation(x)
    lattice_points = quantizer.conway_sloane_quantize(x_rot)

    x_reconstructed_rot = lattice_points
    x_reconstructed = hadamard_rotation(x_reconstructed_rot)
    reconstructed = (x_reconstructed * scale).view(vocab, d_model)

    return reconstructed, lattice_points

def storage_size_bytes(lattice_points: torch.Tensor) -> int:
    doubled = (lattice_points * 2).round()
    max_abs = doubled.abs().max().item()
    assert max_abs <= 127, f"lattice coordinates too large for int8 storage: max abs = {max_abs}"
    return lattice_points.numel()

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

def sample_generate(model, tokenizer, device, prompt, max_new_tokens=60, seed=0,
                    rep_penalty=1.3, temperature=0.7, top_p=0.9, do_sample=True):
    torch.manual_seed(seed)
    ids = tokenizer.encode(prompt).ids
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if ids.size(1) >= model.max_seq_len:
                break
            logits, _ = model(ids)
            next_logits = logits[0, -1].clone()
            
            if not do_sample:
                # Greedy decoding
                next_id = next_logits.argmax().item()
                ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
                continue
                
            for tok in set(ids[0].tolist()):
                next_logits[tok] /= rep_penalty
            next_logits = next_logits / temperature
            probs = F.softmax(next_logits, dim=-1)
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = cum - sorted_probs > top_p
            sorted_probs[mask] = 0
            sorted_probs = sorted_probs / sorted_probs.sum()
            next_tok = sorted_idx[torch.multinomial(sorted_probs, 1)]
            ids = torch.cat([ids, next_tok.view(1, 1)], dim=1)
            
    return tokenizer.decode(ids[0].tolist())

def swap_bitlinear_with_2bit(model: nn.Module):
    modules_to_swap = []
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            modules_to_swap.append((name, module))
            
    for name, module in modules_to_swap:
        if "." in name:
            parent_name, attr_name = name.rsplit(".", 1)
            parent = dict(model.named_modules())[parent_name]
        else:
            parent = model
            attr_name = name
            
        new_layer = FusedPacked2BitLinear(
            in_features=module.in_features,
            out_features=module.out_features,
            bias=module.bias is not None,
            apply_rmsnorm=module.apply_rmsnorm
        ).to(module.weight.device)
        setattr(parent, attr_name, new_layer)

def save_final_packed_2bit_model(model: BitWikiLM, vocab_size: int, out_path: str, device):
    bitlinear_names = {name for name, m in model.named_modules() if isinstance(m, BitLinear)}

    quantized = {}
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w_quant, gamma = module.quantize_weights()
            quantized[name] = {
                "packed": pack_2bit(w_quant),
                "gamma": gamma.item(),
                "shape": tuple(module.weight.shape),
                "numel": module.weight.numel(),
                "bias": module.bias.detach().clone() if module.bias is not None else None,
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
    print(f"\nSaved final 2-bit packed model to {out_path}")
    print(f"  BitLinear layers packed (2-bit): {len(quantized)}  bytes: {packed_total / (1024**2):.2f} MB")
    print(f"  Embedding table (E8-quantized int8): {emb_storage_bytes / (1024**2):.2f} MB")
    print(f"  Remaining non-quantized params (pos_emb, norms): {other_total / (1024**2):.2f} MB")
    print(f"  Actual file size on disk: {on_disk / (1024**2):.2f} MB")

def load_final_packed_2bit_model(path: str, device=None) -> BitWikiLM:
    device = device or torch.device("cpu")
    artifact = torch.load(path, map_location=device, weights_only=False)

    model = BitWikiLM(vocab_size=artifact["vocab_size"], scaling_mode="median",
                      use_checkpoint=False, **artifact["config"]).to(device)

    # Swap active BitLinear layers with FusedPacked2BitLinear
    swap_bitlinear_with_2bit(model)

    state = model.state_dict()
    for name, tensor in artifact["other"].items():
        state[name].copy_(tensor)

    modules_by_name = dict(model.named_modules())
    for name, entry in artifact["quantized"].items():
        module = modules_by_name[name]
        assert isinstance(module, FusedPacked2BitLinear)
        module.load_packed_weights(entry["packed"].to(device), entry["gamma"])
        if entry["bias"] is not None:
            module.bias.data.copy_(entry["bias"].to(device))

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
    parser.add_argument("--checkpoint", default=os.path.join(HERE, "checkpoints", "final.pt"))
    parser.add_argument("--out", default=os.path.join(HERE, "checkpoints", "final_packed_2bit_model.pt"))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    print(f"Loading checkpoint {args.checkpoint}...")
    if not os.path.exists(args.checkpoint):
        print(f"Checkpoint not found at {args.checkpoint}. Packing from latest.pt instead...")
        args.checkpoint = os.path.join(HERE, "checkpoints", "latest.pt")
        if not os.path.exists(args.checkpoint):
            raise FileNotFoundError("No model checkpoint found to pack.")
            
    sd = torch.load(args.checkpoint, map_location=device, weights_only=True)
    use_qat_emb = "token_emb.lambda_t" in sd["model"]
    print(f"Auto-detected use_qat_embedding = {use_qat_emb}")
    model = BitWikiLM(vocab_size=tokenizer.get_vocab_size(), scaling_mode="median",
                      use_checkpoint=False, use_qat_embedding=use_qat_emb, **MODEL_CONFIG).to(device)
    model.load_state_dict(sd["model"])
    model.eval()

    prompts = [
        "Dublin is the capital of",
        "London is the capital of",
        "Simple English Wikipedia is",
        "The United States of America is",
        "A computer is a machine that",
    ]
    
    print("\nGenerating reference completions from the live in-memory model (greedy decoding)...")
    reference_greedy = [sample_generate(model, tokenizer, device, p, seed=i, do_sample=False) for i, p in enumerate(prompts)]
    for p, r in zip(prompts, reference_greedy):
        print(f"  {r!r}")

    # Substitute quantized embeddings into the live model to see the direct lossy effect before saving
    print("\nApplying E8 embedding quantization to the live model in memory...")
    quantizer = E8LatticeQuantizer(device=device)
    emb = model.token_emb.weight.detach()
    best_scale, best_err = find_best_scale(
        emb, quantizer, [0.004, 0.006, 0.008, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.15, 0.20])
    print(f"Chosen scale: {best_scale} (reconstruction error: {best_err:.4f})")
    recon_emb, lattice_points = quantize_embedding_table(emb, best_scale, quantizer)
    
    with torch.no_grad():
        model.token_emb.weight.copy_(recon_emb)
    
    print("\nGenerating completions with in-memory E8-quantized embedding (greedy decoding)...")
    quant_greedy = [sample_generate(model, tokenizer, device, p, seed=i, do_sample=False) for i, p in enumerate(prompts)]
    match_greedy_live = 0
    for i, p in enumerate(prompts):
        print(f"  {quant_greedy[i]!r}")
        if quant_greedy[i] == reference_greedy[i]:
            match_greedy_live += 1
    print(f"{match_greedy_live}/{len(prompts)} greedy completions identical to baseline.")

    # Reload baseline checkpoint for packing
    print("\nReloading clean model weights for saving final packed model...")
    model.load_state_dict(sd["model"])
    
    print("\nPacking and saving combined 2-bit weight + E8-embedding artifact...")
    save_final_packed_2bit_model(model, tokenizer.get_vocab_size(), args.out, device)

    original_size = os.path.getsize(args.checkpoint)
    packed_size = os.path.getsize(args.out)
    print(f"\nOriginal checkpoint: {original_size / (1024**2):.2f} MB")
    print(f"2-bit Packed artifact: {packed_size / (1024**2):.2f} MB")
    print(f"Ratio: {original_size / packed_size:.2f}x smaller")

    del model
    print("\nReloading purely from the saved 2-bit packed file (fresh process simulation with swapped module)...")
    reloaded = load_final_packed_2bit_model(args.out, device=device)

    print("\nRe-generating from the disk-only reload with the SAME seeds (greedy decoding):")
    match_greedy_packed = 0
    for i, p in enumerate(prompts):
        text = sample_generate(reloaded, tokenizer, device, p, seed=i, do_sample=False)
        print(f"  {text!r}")
        if text == quant_greedy[i]:
            match_greedy_packed += 1
    print(f"\n{match_greedy_packed}/{len(prompts)} greedy completions byte-for-byte identical to the in-memory quantized model.")

if __name__ == "__main__":
    main()
