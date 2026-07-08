"""
Phase 2 follow-up: Qwen3-0.6B Model Packing & Compression.
Swaps standard Linear modules for FusedPacked2BitLinear and E8-quantizes the embedding table.
Verifies file compression ratio and reloaded inference output coherence.
"""
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BitLinear,
    FusedPacked2BitLinear,
    FusedPackedTernaryLinear,
    QWEN3_BITLINEAR_TARGETS,
    pack_2bit,
    unpack_2bit,
    pack_ternary,
    unpack_ternary,
    E8LatticeQuantizer,
    hadamard_rotation,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
OUT_PATH = "qwen3_packed_2bit_model.pt"
GROUP_DIM = 8


def dtype_to_name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def dtype_from_name(name: str | None) -> torch.dtype:
    if name in {None, "float32"}:
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported artifact dtype {name!r}.")


def quantize_embedding_table(emb_weight: torch.Tensor, scale: float, quantizer: E8LatticeQuantizer):
    vocab, d_model = emb_weight.shape
    assert d_model % GROUP_DIM == 0
    n_groups = d_model // GROUP_DIM

    # Scale and Hadamard rotate
    x = emb_weight.detach().view(vocab, n_groups, GROUP_DIM) / scale
    x_rot = hadamard_rotation(x)
    
    # Conway-Sloane E8 quantization
    lattice_points = quantizer.conway_sloane_quantize(x_rot)

    # Reconstruct and rotate back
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


def sample_generate(model, tokenizer, device, prompt, max_new_tokens=25, seed=0, do_sample=False):
    torch.manual_seed(seed)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    ids = inputs["input_ids"]
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            out = model(input_ids=ids)
            next_logits = out.logits[0, -1].clone()
            
            if not do_sample:
                # Greedy
                next_id = next_logits.argmax().item()
                ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
            else:
                probs = F.softmax(next_logits / 0.7, dim=-1)
                next_tok = torch.multinomial(probs, 1)
                ids = torch.cat([ids, next_tok.view(1, 1)], dim=1)
                
    return tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)


def normalize_target_modules(target_modules=None) -> tuple[str, ...]:
    return tuple(sorted(target_modules or QWEN3_BITLINEAR_TARGETS))


def swap_to_packed_linear(
    model: nn.Module,
    target_modules=None,
    bits: int = 2,
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
) -> int:
    """Replaces target submodules with FusedPacked2BitLinear or FusedPackedTernaryLinear in place."""
    targets = set(normalize_target_modules(target_modules))
    n_swapped = 0

    from neuro_symbolic.qwen_surgery import get_target_decoder_layers
    target_layers = get_target_decoder_layers(model, exclude_start_layers, exclude_end_layers)
    if target_layers:
        target_submodules = set()
        for layer in target_layers:
            target_submodules.update(layer.modules())
    else:
        target_submodules = set(model.modules())

    for parent_name, parent in model.named_modules():
        if parent not in target_submodules:
            continue
        for child_name, child in list(parent.named_children()):
            if child_name in targets and isinstance(child, (nn.Linear, BitLinear)):
                in_features = child.in_features
                out_features = child.out_features
                bias = child.bias is not None

                if bits == 2:
                    packed_layer = FusedPacked2BitLinear(
                        in_features,
                        out_features,
                        bias=bias,
                        apply_rmsnorm=False,
                    )
                elif bits == 1:
                    packed_layer = FusedPackedTernaryLinear(
                        in_features,
                        out_features,
                        bias=bias,
                        apply_rmsnorm=False,
                    )
                else:
                    raise ValueError(f"Unsupported packing bits: {bits}")

                packed_layer = packed_layer.to(child.weight.device if hasattr(child, "weight") else "cuda")
                setattr(parent, child_name, packed_layer)
                n_swapped += 1
    return n_swapped


def swap_to_packed_2bit_linear(model: nn.Module, target_modules=None) -> int:
    """Deprecated backward compatibility alias for swap_to_packed_linear with bits=2."""
    return swap_to_packed_linear(model, target_modules=target_modules, bits=2)



def save_packed_qwen_model(
    model,
    tokenizer,
    out_path,
    device,
    target_modules=None,
    quantize_embeddings: bool = True,
    bits: int = 2,
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
):
    target_modules = normalize_target_modules(target_modules)
    bitlinear_names = {name for name, m in model.named_modules() if isinstance(m, BitLinear)}

    print(f"\n[Packing] Packing BitLinear weight matrices to {bits}-bit/ternary bytes...")
    quantized = {}
    for name, module in model.named_modules():
        if isinstance(module, BitLinear):
            w_quant, gamma = module.quantize_weights()
            if bits == 2:
                packed = pack_2bit(w_quant)
            elif bits == 1:
                packed = pack_ternary(w_quant)
            else:
                raise ValueError(f"Unsupported bits: {bits}")

            quantized[name] = {
                "packed": packed,
                "gamma": gamma.item(),
                "shape": tuple(module.weight.shape),
                "numel": module.weight.numel(),
            }

    embedding = None
    if quantize_embeddings:
        print("\n[Packing] Conway-Sloane E8 embedding quantization...")
        quantizer = E8LatticeQuantizer(device=device)
        emb = model.model.embed_tokens.weight.detach()
        best_scale, best_err = find_best_scale(
            emb, quantizer, [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10])
        print(f"  Selected scale: {best_scale} (reconstruction error: {best_err:.4f})")
        _, lattice_points = quantize_embedding_table(emb, best_scale, quantizer)
        embedding = {
            "lattice_points": (lattice_points * 2).round().to(torch.int8),
            "scale": best_scale,
        }

    other = {}
    skipped_names = set(bitlinear_names)
    if quantize_embeddings:
        skipped_parameter_names = {"model.embed_tokens.weight", "lm_head.weight"}
    else:
        skipped_parameter_names = set()
    for name, p in model.named_parameters():
        owner = name.rsplit(".", 1)[0]
        if owner in skipped_names or name in skipped_parameter_names:
            continue
        other[name] = p.detach().clone()

    artifact = {
        "model_name": MODEL_NAME,
        "dtype": dtype_to_name(next(model.parameters()).dtype),
        "target_modules": list(target_modules),
        "quantize_embeddings": quantize_embeddings,
        "bits": bits,
        "exclude_start_layers": exclude_start_layers,
        "exclude_end_layers": exclude_end_layers,
        "quantized": quantized,
        "embedding": embedding,
        "other": other,
    }
    torch.save(artifact, out_path)
    print(f"\n[Packing] Packed model saved to {out_path}")


def load_packed_qwen_model(path: str, device=None) -> AutoModelForCausalLM:
    device = device or torch.device("cpu")
    print(f"\n[Reload] Loading packed artifact from {path}...")
    artifact = torch.load(path, map_location=device, weights_only=False)

    print("  Initializing base model shell...")
    model = AutoModelForCausalLM.from_pretrained(
        artifact["model_name"],
        dtype=dtype_from_name(artifact.get("dtype")),
    ).to(device)
    
    bits = artifact.get("bits", 2)
    exclude_start_layers = artifact.get("exclude_start_layers", 0)
    exclude_end_layers = artifact.get("exclude_end_layers", 0)

    print(f"  Swapping linear projections to FusedPacked{bits}BitLinear/Ternary...")
    target_modules = artifact.get("target_modules", QWEN3_BITLINEAR_TARGETS)
    n_swapped = swap_to_packed_linear(
        model,
        target_modules=target_modules,
        bits=bits,
        exclude_start_layers=exclude_start_layers,
        exclude_end_layers=exclude_end_layers,
    )
    print(f"  Swapped {n_swapped} layers.")

    # Load non-quantized weights
    print("  Loading norm and bias parameters...")
    state = model.state_dict()
    for name, tensor in artifact["other"].items():
        state[name].copy_(tensor)

    # Load packed weights
    print(f"  Unpacking and loading {bits}-bit/ternary projection weights...")
    modules_by_name = dict(model.named_modules())
    for name, entry in artifact["quantized"].items():
        module = modules_by_name[name]
        module.load_packed_weights(entry["packed"], entry["gamma"])

    # Load E8 embedding table
    emb_entry = artifact["embedding"]
    if emb_entry is not None:
        print("  Reconstructing E8-quantized embedding table...")
        lattice_points = emb_entry["lattice_points"].to(device).float() / 2.0
        scale = emb_entry["scale"]
        reconstructed_rot = lattice_points.view(lattice_points.size(0), -1, 8)
        reconstructed = hadamard_rotation(reconstructed_rot) * scale

        with torch.no_grad():
            reconstructed_weight = reconstructed.view_as(model.model.embed_tokens.weight)
            model.model.embed_tokens.weight.copy_(reconstructed_weight)
            # Ensure tied output projection is synced
            if hasattr(model, "lm_head") and model.lm_head.weight is not model.model.embed_tokens.weight:
                model.lm_head.weight.copy_(reconstructed_weight)

    model.eval()
    print("  Reload completed successfully.")
    return model


def main():
    import sys
    import argparse
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except AttributeError:
        pass

    parser = argparse.ArgumentParser(description="Pack Qwen3 model")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--out-path", default=OUT_PATH)
    parser.add_argument("--bits", type=int, choices=(1, 2), default=2)
    parser.add_argument("--exclude-start-layers", type=int, default=0)
    parser.add_argument("--exclude-end-layers", type=int, default=0)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Packing bits: {args.bits}")
    print(f"Exclusions: exclude_start={args.exclude_start_layers}, exclude_end={args.exclude_end_layers}")

    print("Loading model and swap to BitLinear...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, dtype=torch.float32).to(device)
    swap_linear_to_bitlinear(
        model,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
    )
    set_bitlinear_lambda(model, 1.0)
    model.eval()

    prompts = [
        "The capital of France is",
        "Artificial intelligence is a branch of",
        "A standard computer consists of",
    ]

    print("\nGenerating completions from in-memory BitLinear model with original embedding (greedy):")
    unquantized_greedy = []
    for i, p in enumerate(prompts):
        res = sample_generate(model, tokenizer, device, p, seed=i, do_sample=False)
        unquantized_greedy.append(res)
        print(f"  Prompt: {p!r} -> Completion: {res!r}")

    # Get E8 quantized embedding table and apply it in-memory
    print("\nApplying E8 embedding quantization in-memory for parity baseline...")
    quantizer = E8LatticeQuantizer(device=device)
    emb = model.model.embed_tokens.weight.detach()
    best_scale, best_err = find_best_scale(
        emb, quantizer, [0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10])
    print(f"  Selected scale: {best_scale} (reconstruction error: {best_err:.4f})")
    recon_emb, lattice_points = quantize_embedding_table(emb, best_scale, quantizer)
    with torch.no_grad():
        model.model.embed_tokens.weight.copy_(recon_emb)
        # Ensure tied output projection is synced
        if hasattr(model, "lm_head") and model.lm_head.weight is not model.model.embed_tokens.weight:
            model.lm_head.weight.copy_(recon_emb)

    print("\nGenerating completions from in-memory BitLinear model with quantized embedding (greedy):")
    quantized_greedy = []
    for i, p in enumerate(prompts):
        res = sample_generate(model, tokenizer, device, p, seed=i, do_sample=False)
        quantized_greedy.append(res)
        print(f"  Prompt: {p!r} -> Completion: {res!r}")

    # Pack and save
    save_packed_qwen_model(
        model,
        tokenizer,
        args.out_path,
        device,
        bits=args.bits,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
    )

    # Size stats
    orig_size_bytes = 1.2 * 1024 * 1024 * 1024 # Qwen3-0.6B FP16 is approx 1.2 GB
    packed_size_bytes = os.path.getsize(args.out_path)
    print(f"\nOriginal FP16 size (estimate): {orig_size_bytes / (1024**2):.2f} MB")
    print(f"Packed {args.bits}-Bit + E8 model size: {packed_size_bytes / (1024**2):.2f} MB")
    print(f"Compression ratio: {orig_size_bytes / packed_size_bytes:.2f}x smaller")

    # Reload
    del model
    torch.cuda.empty_cache()
    
    reloaded = load_packed_qwen_model(args.out_path, device=device)

    print("\nGenerating completions from the reloaded packed model (greedy):")
    reloaded_greedy = []
    unquantized_matches = 0
    quantized_matches = 0
    for i, p in enumerate(prompts):
        res = sample_generate(reloaded, tokenizer, device, p, seed=i, do_sample=False)
        reloaded_greedy.append(res)
        print(f"  Prompt: {p!r} -> Completion: {res!r}")
        if res == unquantized_greedy[i]:
            unquantized_matches += 1
        if res == quantized_greedy[i]:
            quantized_matches += 1

    print(f"\nInference coherence verification (vs original unquantized embedding): {unquantized_matches}/{len(prompts)} identical greedy completions.")
    print(f"Inference coherence verification (vs in-memory quantized embedding): {quantized_matches}/{len(prompts)} identical greedy completions.")
    
    assert quantized_matches == len(prompts), "Error: Reloaded model output does not match in-memory quantized model!"
    print("Packing workflow completed successfully.")


if __name__ == "__main__":
    main()
