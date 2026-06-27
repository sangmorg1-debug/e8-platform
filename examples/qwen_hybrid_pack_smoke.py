"""
Train the current best Qwen hybrid target, save packed projection weights,
reload them, and verify eval-loss equivalence.

This intentionally disables E8 embedding quantization by default. The goal is
to isolate whether the selected BitLinear target family survives
pack/save/reload without changing the measured language-model loss.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.pack_qwen import load_packed_qwen_model, save_packed_qwen_model
from examples.qwen_vram_smoke import (
    MODEL_NAME,
    SUPPORTED_DISTILL_TEACHER_MODES,
    SUPPORTED_SCALING_MODES,
    SUPPORTED_SCHEDULES,
    TARGET_FAMILIES,
    build_strided_text_batches,
    build_text_batches,
    cuda_memory_snapshot,
    evaluate_text_loss,
    json_safe_report,
    load_quality_texts,
    load_qwen_model,
    prepare_qwen_for_block_cycling,
    print_report,
    resolve_dtype,
    run_tiny_training_steps,
    set_bitlinear_lambda,
    target_modules_for_family,
)


def run_pack_smoke(args) -> dict[str, object]:
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading tokenizer and {args.model_name} on {device} with dtype={args.dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = load_qwen_model(args.model_name, dtype, device)

    texts = load_quality_texts(args.quality_text)
    if args.quality_split == "interleaved":
        train_batches = build_strided_text_batches(
            tokenizer,
            texts,
            args.seq_len,
            args.train_batches,
            device,
            start_window=0,
            window_stride=2,
        )
        eval_batches = build_strided_text_batches(
            tokenizer,
            texts,
            args.seq_len,
            args.eval_batches,
            device,
            start_window=1,
            window_stride=2,
        )
    else:
        train_batches = build_text_batches(tokenizer, texts, args.seq_len, args.train_batches, device)
        eval_batches = build_text_batches(tokenizer, list(reversed(texts)), args.seq_len, args.eval_batches, device)

    target_modules = target_modules_for_family(args.target_family)
    print("Preparing BitLinear hybrid target...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=0.0,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
        target_modules=target_modules,
        scaling_mode=args.scaling_mode,
    )

    print("Training hybrid target before packing...")
    reference = evaluate_text_loss(model, eval_batches)
    set_bitlinear_lambda(model, 1.0)
    zero_shot = evaluate_text_loss(model, eval_batches)
    training = run_tiny_training_steps(
        model,
        setup,
        train_batches,
        steps=args.steps,
        rotate_every=args.rotate_every,
        batch_size=args.batch_size,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
        schedule=args.schedule,
        eval_batches=eval_batches,
        reference_loss=reference["loss"],
        zero_shot_loss=zero_shot["loss"],
        eval_checkpoint_every=args.eval_checkpoint_every,
        restore_best_checkpoint=args.restore_best_checkpoint,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        distill_teacher_mode=args.distill_teacher_mode,
    )

    set_bitlinear_lambda(model, 1.0)
    source_loss = evaluate_text_loss(model, eval_batches)
    save_packed_qwen_model(
        model,
        tokenizer,
        args.pack_out,
        device,
        target_modules=target_modules,
        quantize_embeddings=args.quantize_embeddings,
    )
    source_peak = cuda_memory_snapshot(device)

    print("Reloading packed projection artifact...")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    reloaded = load_packed_qwen_model(args.pack_out, device=device)
    reloaded_loss = evaluate_text_loss(reloaded, eval_batches)
    reload_peak = cuda_memory_snapshot(device)

    loss_delta = abs(float(reloaded_loss["loss"]) - float(source_loss["loss"]))
    report = {
        "mode": "qwen-hybrid-pack-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "scaling_mode": args.scaling_mode,
        "quantize_embeddings": args.quantize_embeddings,
        "pack_out": args.pack_out,
        "loss_tolerance": args.max_loss_delta,
        "loss_equivalent": loss_delta <= args.max_loss_delta,
        "reference_lambda0": reference,
        "zero_shot_lambda1": zero_shot,
        "source_packed_lambda1": source_loss,
        "reloaded_packed_lambda1": reloaded_loss,
        "loss_delta": loss_delta,
        "training": training,
        "source_peak": source_peak,
        "reload_peak": reload_peak,
    }
    print_report(report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    parser.set_defaults(use_checkpoint=True)
    parser.add_argument("--quality-text", default=None)
    parser.add_argument("--quality-split", choices=("edge", "interleaved"), default="interleaved")
    parser.add_argument("--target-family", choices=tuple(TARGET_FAMILIES), default="attention_gate")
    parser.add_argument("--scaling-mode", choices=SUPPORTED_SCALING_MODES, default="mean")
    parser.add_argument("--schedule", choices=SUPPORTED_SCHEDULES, default="full-ternary")
    parser.add_argument("--steps", type=int, default=112)
    parser.add_argument("--rotate-every", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--train-batches", type=int, default=16)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0002)
    parser.add_argument("--inactive-lr", type=float, default=0.0)
    parser.add_argument("--lambda-start", type=float, default=1.0)
    parser.add_argument("--lambda-end", type=float, default=1.0)
    parser.add_argument("--eval-checkpoint-every", type=int, default=28)
    parser.add_argument("--restore-best-checkpoint", action="store_true", default=True)
    parser.add_argument("--distill-weight", type=float, default=2.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--distill-teacher-mode", choices=SUPPORTED_DISTILL_TEACHER_MODES, default="cached-lambda0")
    parser.add_argument("--pack-out", default="artifacts/qwen_attention_gate_projection_only_packed.pt")
    parser.add_argument("--quantize-embeddings", action="store_true")
    parser.add_argument("--max-loss-delta", type=float, default=0.05)
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_pack_smoke(args)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
        print(f"JSON report written to {out_path}")
    if not report["loss_equivalent"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
