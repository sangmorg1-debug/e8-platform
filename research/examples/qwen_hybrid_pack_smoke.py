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
    CHECKPOINT_SELECTION_MODES,
    MODEL_NAME,
    SUPPORTED_DISTILL_TEACHER_MODES,
    SUPPORTED_DISTILL_TOKEN_MODES,
    SUPPORTED_SCALING_MODES,
    SUPPORTED_SCHEDULES,
    TARGET_FAMILIES,
    TRAIN_OBJECTIVES,
    build_mixed_lm_qa_sft_batches,
    build_qa_sft_batches,
    build_strided_text_batches,
    build_text_batches,
    corpus_prompt_records,
    corpus_texts_for_split,
    cuda_memory_snapshot,
    evaluate_generation_quality,
    evaluate_text_loss,
    json_safe_report,
    load_eval_corpus,
    load_quality_texts,
    load_qwen_model,
    prepare_qwen_for_block_cycling,
    print_report,
    resolve_dtype,
    run_tiny_training_steps,
    set_bitlinear_lambda,
    target_modules_for_family,
)


LONG_TRAINING_STEPS = 112


def validate_heldout_training_args(args) -> None:
    if args.steps <= LONG_TRAINING_STEPS:
        return
    if not args.corpus_jsonl:
        raise ValueError(
            f"Longer runs above {LONG_TRAINING_STEPS} steps require --corpus-jsonl "
            "so training and validation data are explicit."
        )
    if args.train_split == args.eval_split:
        raise ValueError("Longer runs require train_split and eval_split to use a different split.")
    if args.eval_checkpoint_every <= 0 or not args.restore_best_checkpoint:
        raise ValueError(
            "Longer runs require eval checkpoint selection: set --eval-checkpoint-every > 0 "
            "and keep --restore-best-checkpoint enabled."
        )
    if args.checkpoint_selection != "generation":
        raise ValueError("Longer runs must use generation checkpoint selection, not loss-only recovery selection.")
    if args.checkpoint_generation_records <= 0:
        raise ValueError("Longer runs require --checkpoint-generation-records > 0.")


def run_pack_smoke(args) -> dict[str, object]:
    from transformers import AutoTokenizer

    validate_heldout_training_args(args)
    if args.compare_e8_embeddings and args.quantize_embeddings:
        raise ValueError("--compare-e8-embeddings expects the primary artifact to be projection-only.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading tokenizer and {args.model_name} on {device} with dtype={args.dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = load_qwen_model(args.model_name, dtype, device)

    corpus_rows: list[dict[str, object]] = []
    generation_records: list[dict[str, object]] = []
    checkpoint_generation_records: list[dict[str, object]] = []
    if args.corpus_jsonl:
        if args.train_split == args.eval_split:
            raise ValueError("Corpus mode requires train_split and eval_split to use different splits.")
        corpus_rows = load_eval_corpus(args.corpus_jsonl)
        train_texts = corpus_texts_for_split(corpus_rows, args.train_split)
        eval_texts = corpus_texts_for_split(corpus_rows, args.eval_split)
        if args.train_objective == "qa-sft":
            train_batches = build_qa_sft_batches(
                tokenizer,
                corpus_prompt_records(corpus_rows, args.train_split),
                args.seq_len,
                args.train_batches,
                device,
            )
        elif args.train_objective == "mixed-lm-qa-sft":
            train_batches = build_mixed_lm_qa_sft_batches(
                tokenizer,
                train_texts,
                corpus_prompt_records(corpus_rows, args.train_split),
                args.seq_len,
                args.train_batches,
                args.mixed_qa_ratio,
                device,
            )
        else:
            train_batches = build_text_batches(tokenizer, train_texts, args.seq_len, args.train_batches, device)
        eval_batches = build_text_batches(tokenizer, eval_texts, args.seq_len, args.eval_batches, device)
        if args.generation_records > 0:
            generation_records = corpus_prompt_records(corpus_rows, args.generation_split)
        if args.checkpoint_generation_records > 0:
            checkpoint_generation_records = corpus_prompt_records(corpus_rows, args.checkpoint_generation_split)
    else:
        if args.generation_records > 0:
            raise ValueError("--generation-records requires --corpus-jsonl.")
        if args.checkpoint_generation_records > 0:
            raise ValueError("--checkpoint-generation-records requires --corpus-jsonl.")
        if args.train_objective != "lm":
            raise ValueError(f"--train-objective {args.train_objective} requires --corpus-jsonl.")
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
    if args.checkpoint_selection == "generation" and not checkpoint_generation_records:
        raise ValueError("--checkpoint-selection generation requires --checkpoint-generation-records > 0.")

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
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
    )

    print("Training hybrid target before packing...")
    reference = evaluate_text_loss(model, eval_batches)
    set_bitlinear_lambda(model, 1.0)
    zero_shot = evaluate_text_loss(model, eval_batches)
    eval_generation_fn = None
    if checkpoint_generation_records:
        def eval_generation_fn(eval_model):
            return evaluate_generation_quality(
                eval_model,
                tokenizer,
                checkpoint_generation_records,
                device,
                max_records=args.checkpoint_generation_records,
                max_new_tokens=args.checkpoint_max_new_tokens,
            )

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
        distill_token_mode=args.distill_token_mode,
        eval_generation_fn=eval_generation_fn,
        checkpoint_selection=args.checkpoint_selection,
        train_objective=args.train_objective,
    )

    set_bitlinear_lambda(model, 1.0)
    source_loss = evaluate_text_loss(model, eval_batches)
    source_generation = None
    if generation_records:
        source_generation = evaluate_generation_quality(
            model,
            tokenizer,
            generation_records,
            device,
            max_records=args.generation_records,
            max_new_tokens=args.max_new_tokens,
        )
    save_packed_qwen_model(
        model,
        tokenizer,
        args.pack_out,
        device,
        target_modules=target_modules,
        quantize_embeddings=args.quantize_embeddings,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
    )
    if args.compare_e8_embeddings:
        save_packed_qwen_model(
            model,
            tokenizer,
            args.e8_pack_out,
            device,
            target_modules=target_modules,
            quantize_embeddings=True,
            exclude_start_layers=args.exclude_start_layers,
            exclude_end_layers=args.exclude_end_layers,
        )
    source_peak = cuda_memory_snapshot(device)

    print("Reloading packed projection artifact...")
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    reloaded = load_packed_qwen_model(args.pack_out, device=device)
    reloaded_loss = evaluate_text_loss(reloaded, eval_batches)
    reloaded_generation = None
    if generation_records:
        reloaded_generation = evaluate_generation_quality(
            reloaded,
            tokenizer,
            generation_records,
            device,
            max_records=args.generation_records,
            max_new_tokens=args.max_new_tokens,
        )
    reload_peak = cuda_memory_snapshot(device)

    e8_embedding_damage = None
    if args.compare_e8_embeddings:
        del reloaded
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        print("Reloading packed projection + E8 embedding artifact...")
        e8_reloaded = load_packed_qwen_model(args.e8_pack_out, device=device)
        e8_loss = evaluate_text_loss(e8_reloaded, eval_batches)
        e8_generation = None
        if generation_records:
            e8_generation = evaluate_generation_quality(
                e8_reloaded,
                tokenizer,
                generation_records,
                device,
                max_records=args.generation_records,
                max_new_tokens=args.max_new_tokens,
            )
        e8_peak = cuda_memory_snapshot(device)
        e8_embedding_damage = {
            "pack_out": args.e8_pack_out,
            "reloaded_packed_lambda1": e8_loss,
            "loss_delta_vs_projection_only": float(e8_loss["loss"]) - float(reloaded_loss["loss"]),
            "generation_quality": e8_generation,
            "avg_generation_f1_delta_vs_projection_only": (
                float(e8_generation["avg_token_overlap_f1"]) - float(reloaded_generation["avg_token_overlap_f1"])
                if e8_generation is not None and reloaded_generation is not None
                else None
            ),
            "reload_peak": e8_peak,
        }

    loss_delta = abs(float(reloaded_loss["loss"]) - float(source_loss["loss"]))
    report = {
        "mode": "qwen-hybrid-pack-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "scaling_mode": args.scaling_mode,
        "exclude_start_layers": args.exclude_start_layers,
        "exclude_end_layers": args.exclude_end_layers,
        "train_objective": args.train_objective,
        "mixed_qa_ratio": args.mixed_qa_ratio if args.train_objective == "mixed-lm-qa-sft" else None,
        "corpus_jsonl": args.corpus_jsonl,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "generation_split": args.generation_split,
        "generation_records": args.generation_records,
        "max_new_tokens": args.max_new_tokens,
        "checkpoint_selection": args.checkpoint_selection,
        "checkpoint_generation_split": args.checkpoint_generation_split,
        "checkpoint_generation_records": args.checkpoint_generation_records,
        "checkpoint_max_new_tokens": args.checkpoint_max_new_tokens,
        "quantize_embeddings": args.quantize_embeddings,
        "pack_out": args.pack_out,
        "loss_tolerance": args.max_loss_delta,
        "loss_equivalent": loss_delta <= args.max_loss_delta,
        "reference_lambda0": reference,
        "zero_shot_lambda1": zero_shot,
        "source_packed_lambda1": source_loss,
        "source_generation_quality": source_generation,
        "reloaded_packed_lambda1": reloaded_loss,
        "reloaded_generation_quality": reloaded_generation,
        "e8_embedding_damage": e8_embedding_damage,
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
    parser.add_argument("--corpus-jsonl", default=None)
    parser.add_argument("--train-split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--eval-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--generation-split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--generation-records", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--checkpoint-selection", choices=CHECKPOINT_SELECTION_MODES, default="recovery")
    parser.add_argument("--checkpoint-generation-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--checkpoint-generation-records", type=int, default=0)
    parser.add_argument("--checkpoint-max-new-tokens", type=int, default=32)
    parser.add_argument("--train-objective", choices=TRAIN_OBJECTIVES, default="lm")
    parser.add_argument("--mixed-qa-ratio", type=float, default=0.5)
    parser.add_argument("--target-family", choices=tuple(TARGET_FAMILIES), default="attention_gate")
    parser.add_argument("--scaling-mode", choices=SUPPORTED_SCALING_MODES, default="mean")
    parser.add_argument("--exclude-start-layers", type=int, default=0)
    parser.add_argument("--exclude-end-layers", type=int, default=0)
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
    parser.add_argument("--no-restore-best-checkpoint", dest="restore_best_checkpoint", action="store_false")
    parser.add_argument("--distill-weight", type=float, default=2.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--distill-teacher-mode", choices=SUPPORTED_DISTILL_TEACHER_MODES, default="cached-lambda0")
    parser.add_argument("--distill-token-mode", choices=SUPPORTED_DISTILL_TOKEN_MODES, default="all")
    parser.add_argument("--pack-out", default="artifacts/qwen_attention_gate_projection_only_packed.pt")
    parser.add_argument("--quantize-embeddings", action="store_true")
    parser.add_argument("--compare-e8-embeddings", action="store_true")
    parser.add_argument("--e8-pack-out", default="artifacts/qwen_attention_gate_projection_plus_e8_packed.pt")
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
