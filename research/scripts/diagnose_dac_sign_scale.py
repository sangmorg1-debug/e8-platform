from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from examples.qwen_vram_smoke import (
    MODEL_NAME,
    build_text_batches,
    corpus_texts_for_split,
    evaluate_text_loss,
    json_safe_report,
    load_eval_corpus,
    load_qwen_model,
    resolve_dtype,
    target_modules_for_family,
)
from neuro_symbolic.qwen_surgery import apply_dac_corrections, set_bitlinear_lambda, swap_linear_to_bitlinear


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "No-training DAC sign/scale diagnostic. Reloads a fresh Qwen model "
            "for each scale, applies the DAC activation-shift report, and "
            "measures lambda=0/lambda=1 loss."
        )
    )
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--corpus-jsonl", default="benchmarks/qwen_eval_corpus_v4.jsonl")
    parser.add_argument("--eval-split", default="validation")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--target-family", default="qkv")
    parser.add_argument("--exclude-start-layers", type=int, default=2)
    parser.add_argument("--exclude-end-layers", type=int, default=2)
    parser.add_argument("--scaling-mode", default="mean")
    parser.add_argument("--dac-report", default="artifacts/activation_shift_report.json")
    parser.add_argument("--scales", nargs="+", type=float, default=[0.0, 0.1, -0.1, 0.25, -0.25, 1.0, -1.0])
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--json-out", default="artifacts/dac_sign_scale_diagnostic_v4.json")
    return parser


def _cleanup_cuda(model) -> None:
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def evaluate_scale(args, eval_batches: torch.Tensor, device: torch.device, dtype: torch.dtype, scale: float) -> dict[str, object]:
    model = load_qwen_model(args.model_name, dtype, device)
    target_modules = target_modules_for_family(args.target_family)
    swapped = swap_linear_to_bitlinear(
        model,
        target_modules=target_modules,
        apply_rmsnorm=False,
        scaling_mode=args.scaling_mode,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
    )
    applied_dac = 0
    if scale != 0.0:
        applied_dac = apply_dac_corrections(model, args.dac_report, correction_scale=scale)

    set_bitlinear_lambda(model, 0.0)
    lambda0 = evaluate_text_loss(model, eval_batches)
    set_bitlinear_lambda(model, 1.0)
    lambda1 = evaluate_text_loss(model, eval_batches)

    result = {
        "scale": scale,
        "swapped_modules": swapped,
        "applied_dac_layers": applied_dac,
        "lambda0": lambda0,
        "lambda1": lambda1,
    }
    _cleanup_cuda(model)
    return result


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name, trust_remote_code=True)
    corpus_rows = load_eval_corpus(args.corpus_jsonl)
    eval_texts = corpus_texts_for_split(corpus_rows, args.eval_split)
    eval_batches = build_text_batches(tokenizer, eval_texts, args.seq_len, args.eval_batches, device)

    rows = []
    for scale in args.scales:
        print(f"Evaluating DAC scale {scale:g}...")
        rows.append(evaluate_scale(args, eval_batches, device, dtype, scale))

    baseline = next((row for row in rows if float(row["scale"]) == 0.0), None)
    if baseline is not None:
        base_l0 = float(baseline["lambda0"]["loss"])
        base_l1 = float(baseline["lambda1"]["loss"])
        for row in rows:
            row["lambda0_delta_vs_scale0"] = float(row["lambda0"]["loss"]) - base_l0
            row["lambda1_delta_vs_scale0"] = float(row["lambda1"]["loss"]) - base_l1

    report = {
        "format": "dac_sign_scale_diagnostic_v1",
        "model_name": args.model_name,
        "corpus_jsonl": args.corpus_jsonl,
        "eval_split": args.eval_split,
        "seq_len": args.seq_len,
        "eval_batches": args.eval_batches,
        "target_family": args.target_family,
        "target_modules": list(target_modules_for_family(args.target_family)),
        "exclude_start_layers": args.exclude_start_layers,
        "exclude_end_layers": args.exclude_end_layers,
        "scaling_mode": args.scaling_mode,
        "dac_report": args.dac_report,
        "rows": rows,
    }

    out_path = Path(args.json_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(json_safe_report(report), indent=2), encoding="utf-8")

    print("\nscale  lambda0_loss  lambda1_loss  d_lambda0  d_lambda1  dac_layers")
    for row in rows:
        print(
            f"{float(row['scale']):>5.2f}  "
            f"{float(row['lambda0']['loss']):>12.4f}  "
            f"{float(row['lambda1']['loss']):>12.4f}  "
            f"{float(row.get('lambda0_delta_vs_scale0', 0.0)):>9.4f}  "
            f"{float(row.get('lambda1_delta_vs_scale0', 0.0)):>9.4f}  "
            f"{int(row['applied_dac_layers']):>10d}"
        )
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
