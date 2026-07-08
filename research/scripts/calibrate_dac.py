import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoTokenizer
from neuro_symbolic.qwen_surgery import (
    swap_linear_to_bitlinear,
    set_bitlinear_lambda,
)
from examples.qwen_vram_smoke import load_qwen_model, load_eval_corpus
from examples.qwen_adapter_smoke import (
    corpus_texts_for_split,
    build_text_batches,
)

def build_parser():
    parser = argparse.ArgumentParser(description="Calibrate Deviation-Aware Correction (DAC) bias vectors.")
    parser.add_argument("--model-name", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--corpus-jsonl", default="benchmarks/qwen_eval_corpus_v4.jsonl")
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--num-batches", type=int, default=4)
    parser.add_argument("--json-out", default="artifacts/activation_shift_report.json")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    return parser

def main():
    args = build_parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float32

    print(f"Loading tokenizer and model {args.model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    model = load_qwen_model(args.model_name, dtype, device)

    # Swap to BitLinear
    swap_linear_to_bitlinear(model, apply_rmsnorm=False)

    corpus_rows = load_eval_corpus(args.corpus_jsonl)
    texts = corpus_texts_for_split(corpus_rows, args.train_split)
    batches = build_text_batches(tokenizer, texts, args.seq_len, args.num_batches, device)

    print("Registering hooks to capture activations...")
    # Gather post_attention_layernorms
    layernorms = []
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layernorms = [layer.post_attention_layernorm for layer in model.model.layers]
    elif hasattr(model, "layers"):
        layernorms = [layer.post_attention_layernorm for layer in model.layers]
    else:
        raise ValueError("Could not locate post_attention_layernorm modules in model.")

    # Dictionary to collect activations
    # key: layer_idx, value: list of activation tensors
    activations_bf16 = {i: [] for i in range(len(layernorms))}
    activations_ternary = {i: [] for i in range(len(layernorms))}

    # Define hook factory
    def make_hook(layer_idx, storage_dict):
        def hook(module, input_args, output_args):
            # input_args[0] is the input to the layernorm, representing attention output + residual
            val = input_args[0].detach().cpu().to(torch.float32)
            storage_dict[layer_idx].append(val)
        return hook

    # 1. Run at lambda = 0.0 (reference BF16)
    set_bitlinear_lambda(model, 0.0)
    hooks = []
    for idx, ln in enumerate(layernorms):
        hooks.append(ln.register_forward_hook(make_hook(idx, activations_bf16)))

    print("Running forward pass for BF16 reference...")
    model.eval()
    with torch.no_grad():
        for batch in batches:
            model(input_ids=batch.unsqueeze(0))

    # Remove hooks
    for h in hooks:
        h.remove()

    # 2. Run at lambda = 1.0 (quantized ternary)
    set_bitlinear_lambda(model, 1.0)
    hooks = []
    for idx, ln in enumerate(layernorms):
        hooks.append(ln.register_forward_hook(make_hook(idx, activations_ternary)))

    print("Running forward pass for Ternary quantized...")
    with torch.no_grad():
        for batch in batches:
            model(input_ids=batch.unsqueeze(0))

    # Remove hooks
    for h in hooks:
        h.remove()

    print("Computing mean activation shifts...")
    # Compute mean shift for each layer
    shifts = {}
    for i in range(len(layernorms)):
        # Concatenate across batches: list of tensors of shape (1, seq_len, hidden)
        bf16_all = torch.cat(activations_bf16[i], dim=0) # (num_batches, seq_len, hidden)
        ternary_all = torch.cat(activations_ternary[i], dim=0)

        # Difference
        diff = ternary_all - bf16_all
        # Average over batch and seq dims: mean of shape (hidden,)
        mean_diff = diff.mean(dim=(0, 1))
        shifts[str(i)] = mean_diff.numpy().tolist()
        print(f"  Layer {i}: mean shift norm = {mean_diff.norm().item():.6f}")

    # Save to JSON
    report = {
        "format": "dac_activation_shift_v1",
        "model_name": args.model_name,
        "layers": shifts,
    }
    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Calibration successful! Shift report written to {out_path}")

if __name__ == "__main__":
    main()
