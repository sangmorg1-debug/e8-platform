"""
Train small full-precision low-rank adapters on top of the compressed Qwen
BitLinear path and evaluate held-out generation quality.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    LowRankAdapter,
    add_low_rank_adapters,
    collect_low_rank_adapter_parameters,
    freeze_non_adapter_parameters,
    load_adapter_state,
    pack_bitlinear_modules,
    save_adapter_state,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)
from examples.qwen_vram_smoke import (
    CHECKPOINT_SELECTION_MODES,
    MODEL_NAME,
    SUPPORTED_DISTILL_TEACHER_MODES,
    SUPPORTED_DISTILL_TOKEN_MODES,
    SUPPORTED_SCALING_MODES,
    TARGET_FAMILIES,
    TRAIN_OBJECTIVES,
    build_mixed_lm_qa_sft_batches,
    build_qa_sft_batches,
    build_text_batches,
    corpus_prompt_records,
    corpus_texts_for_split,
    cuda_memory_snapshot,
    distillation_loss,
    distillation_token_mask,
    evaluate_generation_quality,
    evaluate_text_loss,
    generation_quality_selection_score,
    json_safe_report,
    load_eval_corpus,
    load_qwen_model,
    print_report,
    quality_gate_summary,
    resolve_dtype,
    select_cached_teacher_logits,
    select_training_batch_payload,
    should_eval_checkpoint,
    target_modules_for_family,
)


def build_training_batches(args, tokenizer, corpus_rows, device: torch.device):
    train_texts = corpus_texts_for_split(corpus_rows, args.train_split)
    if args.train_objective == "qa-sft":
        return build_qa_sft_batches(
            tokenizer,
            corpus_prompt_records(corpus_rows, args.train_split),
            args.seq_len,
            args.train_batches,
            device,
        )
    if args.train_objective == "mixed-lm-qa-sft":
        return build_mixed_lm_qa_sft_batches(
            tokenizer,
            train_texts,
            corpus_prompt_records(corpus_rows, args.train_split),
            args.seq_len,
            args.train_batches,
            args.mixed_qa_ratio,
            device,
        )
    return build_text_batches(tokenizer, train_texts, args.seq_len, args.train_batches, device)


def capture_adapter_weights(model: nn.Module) -> list[dict[str, torch.Tensor]]:
    snapshots = []
    for module in model.modules():
        if isinstance(module, LowRankAdapter):
            entry = {
                "lora_a": module.lora_a.weight.detach().cpu().clone(),
                "lora_b": module.lora_b.weight.detach().cpu().clone(),
            }
            if module.dora_m is not None:
                entry["dora_m"] = module.dora_m.detach().cpu().clone()
            if module.hgf_gate is not None:
                entry["hgf_gate"] = module.hgf_gate.detach().cpu().clone()
            snapshots.append(entry)
    return snapshots


def restore_adapter_weights(model: nn.Module, snapshot: list[dict[str, torch.Tensor]]) -> None:
    modules = [module for module in model.modules() if isinstance(module, LowRankAdapter)]
    if len(modules) != len(snapshot):
        raise ValueError(f"Snapshot has {len(snapshot)} adapters, but model has {len(modules)}.")
    with torch.no_grad():
        for module, state in zip(modules, snapshot):
            module.lora_a.weight.copy_(state["lora_a"].to(device=module.lora_a.weight.device, dtype=module.lora_a.weight.dtype))
            module.lora_b.weight.copy_(state["lora_b"].to(device=module.lora_b.weight.device, dtype=module.lora_b.weight.dtype))
            if "dora_m" in state and module.dora_m is not None:
                module.dora_m.copy_(state["dora_m"].to(device=module.dora_m.device, dtype=module.dora_m.dtype))
            if "hgf_gate" in state and module.hgf_gate is not None:
                module.hgf_gate.copy_(state["hgf_gate"].to(device=module.hgf_gate.device, dtype=module.hgf_gate.dtype))


def build_lambda0_teacher_cache(model: nn.Module, batch_pool) -> torch.Tensor:
    was_training = model.training
    set_bitlinear_lambda(model, 0.0)
    model.eval()
    cached_rows = []
    input_pool = batch_pool["input_ids"] if isinstance(batch_pool, dict) else batch_pool
    with torch.no_grad():
        for row in input_pool:
            cached_rows.append(model(input_ids=row.unsqueeze(0)).logits.detach().cpu())
    set_bitlinear_lambda(model, 1.0)
    if was_training:
        model.train()
    return torch.cat(cached_rows, dim=0)


def choose_adapter_checkpoint(current: dict[str, object] | None, candidate: dict[str, object], mode: str):
    if current is None:
        return candidate
    if mode == "generation":
        cand = float(candidate.get("generation_selection_score", float("-inf")))
        cur = float(current.get("generation_selection_score", float("-inf")))
        if cand > cur:
            return candidate
        if cand < cur:
            return current
    cand_recovery = float(candidate["recovered_zero_shot_regression_fraction"])
    cur_recovery = float(current["recovered_zero_shot_regression_fraction"])
    if cand_recovery > cur_recovery:
        return candidate
    if cand_recovery == cur_recovery and float(candidate["loss"]) < float(current["loss"]):
        return candidate
    return current


def run_adapter_training_steps(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    batch_pool,
    *,
    steps: int,
    batch_size: int,
    eval_batches: torch.Tensor,
    reference_loss: float,
    zero_shot_loss: float,
    eval_checkpoint_every: int,
    distill_weight: float,
    distill_temperature: float,
    distill_teacher_mode: str,
    distill_token_mode: str,
    eval_generation_fn,
    checkpoint_selection: str,
    min_generation_score_to_continue: float = 0.0,
    lambda_warmup_steps: int = 0,
    teacher_cache_override: torch.Tensor | None = None,
) -> dict[str, object]:
    if checkpoint_selection not in CHECKPOINT_SELECTION_MODES:
        raise ValueError(f"Unsupported checkpoint_selection {checkpoint_selection!r}.")
    teacher_cache = None
    if distill_weight > 0 and distill_teacher_mode == "cached-lambda0":
        teacher_cache = teacher_cache_override
        if teacher_cache is None:
            teacher_cache = build_lambda0_teacher_cache(model, batch_pool)

    losses: list[float] = []
    task_losses: list[float] = []
    distill_losses: list[float] = []
    lambda_history: list[float] = []
    eval_checkpoints: list[dict[str, object]] = []
    best_eval_checkpoint = None
    best_snapshot = None
    stopped_early = False
    stopped_early_at_step = None
    stopped_early_reason = None
    start = time.perf_counter()

    model.train()
    for step in range(steps):
        # Calculate dynamic lambda
        current_lambda = min(1.0, step / lambda_warmup_steps) if lambda_warmup_steps > 0 else 1.0
        lambda_history.append(current_lambda)
        set_bitlinear_lambda(model, current_lambda)

        # HGF 3-stage gate scheduling
        warmup_end = int(0.3 * steps)
        regularize_end = int(0.7 * steps)
        for m in model.modules():
            if isinstance(m, LowRankAdapter) and m.use_hgf:
                if step < warmup_end:
                    m.hgf_gate.requires_grad = True
                elif step < regularize_end:
                    m.hgf_gate.requires_grad = True
                    # Regularization: clamp gate value to prevent bypassing ternary backbone
                    with torch.no_grad():
                        m.hgf_gate.clamp_(max=0.0)
                else:
                    m.hgf_gate.requires_grad = False

        payload = select_training_batch_payload(batch_pool, step, batch_size)
        input_ids = payload["input_ids"]
        labels = payload["labels"]
        batch_indices = payload["indices"]

        teacher_logits = None
        if distill_weight > 0:
            if distill_teacher_mode == "cached-lambda0":
                teacher_logits = select_cached_teacher_logits(teacher_cache, batch_indices, input_ids.device)
            else:
                set_bitlinear_lambda(model, 0.0)
                model.eval()
                with torch.no_grad():
                    teacher_logits = model(input_ids=input_ids).logits.detach()
                set_bitlinear_lambda(model, current_lambda)
                model.train()

        optimizer.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, labels=labels)
        task_loss = out.loss
        distill = (
            distillation_loss(
                out.logits,
                teacher_logits,
                temperature=distill_temperature,
                token_mask=distillation_token_mask(payload, distill_token_mode),
            )
            if teacher_logits is not None
            else out.loss.new_zeros(())
        )
        total_loss = task_loss + (distill_weight * distill)
        total_loss.backward()
        optimizer.step()

        losses.append(float(total_loss.detach().cpu()))
        task_losses.append(float(task_loss.detach().cpu()))
        distill_losses.append(float(distill.detach().cpu()))
        print(
            f"  step={step + 1}/{steps} "
            f"batch_indices={batch_indices} "
            f"lambda_t={current_lambda:.4f} "
            f"loss={losses[-1]:.4f} "
            f"task_loss={task_losses[-1]:.4f} "
            f"distill_loss={distill_losses[-1]:.4f}"
        )

        if should_eval_checkpoint(step, steps, eval_checkpoint_every):
            set_bitlinear_lambda(model, 1.0)
            metrics = evaluate_text_loss(model, eval_batches)
            quality = quality_gate_summary(reference_loss, zero_shot_loss, metrics["loss"])
            checkpoint = {"step": step + 1, **metrics, **quality}
            if eval_generation_fn is not None:
                generation_quality = eval_generation_fn(model)
                checkpoint["generation_quality"] = generation_quality
                checkpoint["generation_selection_score"] = generation_quality_selection_score(generation_quality)
            eval_checkpoints.append(checkpoint)
            chosen = choose_adapter_checkpoint(best_eval_checkpoint, checkpoint, checkpoint_selection)
            if chosen is checkpoint:
                best_eval_checkpoint = checkpoint
                best_snapshot = capture_adapter_weights(model)
            print(
                f"  eval_checkpoint step={step + 1}/{steps} "
                f"loss={metrics['loss']:.4f} "
                f"recovery={quality['recovered_zero_shot_regression_fraction']:.4f}"
            )
            if min_generation_score_to_continue > 0.0 and len(eval_checkpoints) == 1:
                gate_score = float(checkpoint.get("generation_selection_score", 0.0))
                if gate_score < min_generation_score_to_continue:
                    stopped_early = True
                    stopped_early_at_step = step + 1
                    stopped_early_reason = (
                        f"generation_selection_score {gate_score:.4f} "
                        f"< threshold {min_generation_score_to_continue:.4f}"
                    )
                    print(f"  [gate] {stopped_early_reason}; stopping training early.")
                    break
            model.train()

    if best_snapshot is not None:
        restore_adapter_weights(model, best_snapshot)

    return {
        "steps": steps,
        "checkpoint_selection": checkpoint_selection,
        "distill_weight": distill_weight,
        "distill_temperature": distill_temperature,
        "distill_teacher_mode": distill_teacher_mode,
        "distill_token_mode": distill_token_mode,
        "min_generation_score_to_continue": min_generation_score_to_continue,
        "cached_teacher_rows": int(teacher_cache.shape[0]) if teacher_cache is not None else 0,
        "eval_checkpoints": eval_checkpoints,
        "best_eval_checkpoint": best_eval_checkpoint,
        "stopped_early": stopped_early,
        "stopped_early_at_step": stopped_early_at_step,
        "stopped_early_reason": stopped_early_reason,
        "elapsed_seconds": time.perf_counter() - start,
        "losses": losses,
        "task_losses": task_losses,
        "distill_losses": distill_losses,
        "lambda_history": lambda_history,
        "final_loss": losses[-1] if losses else None,
        "final_task_loss": task_losses[-1] if task_losses else None,
        "final_distill_loss": distill_losses[-1] if distill_losses else None,
    }


def run_adapter_smoke(args) -> dict[str, object]:
    from transformers import AutoTokenizer

    if args.train_objective not in TRAIN_OBJECTIVES:
        raise ValueError(f"Unsupported train_objective {args.train_objective!r}.")
    if args.distill_teacher_mode not in SUPPORTED_DISTILL_TEACHER_MODES:
        raise ValueError(f"Unsupported distill_teacher_mode {args.distill_teacher_mode!r}.")
    if args.distill_token_mode not in SUPPORTED_DISTILL_TOKEN_MODES:
        raise ValueError(f"Unsupported distill_token_mode {args.distill_token_mode!r}.")
    if args.adapter_on_packed and args.use_dora:
        raise ValueError("--adapter-on-packed currently supports plain LoRA only; omit --use-dora.")
    if args.adapter_on_packed and args.use_hgf:
        raise ValueError("--adapter-on-packed currently supports plain LoRA only; omit --use-hgf.")
    if args.adapter_on_packed and args.lambda_warmup_steps:
        raise ValueError("--adapter-on-packed uses a fixed packed lambda-1 base; omit --lambda-warmup-steps.")
    if args.adapter_on_packed and args.distill_weight > 0 and args.distill_teacher_mode != "cached-lambda0":
        raise ValueError("--adapter-on-packed distillation requires --distill-teacher-mode cached-lambda0.")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    corpus_rows = load_eval_corpus(args.corpus_jsonl)
    train_batches = build_training_batches(args, tokenizer, corpus_rows, device)
    eval_texts = corpus_texts_for_split(corpus_rows, args.eval_split)
    eval_batches = build_text_batches(tokenizer, eval_texts, args.seq_len, args.eval_batches, device)
    generation_records = corpus_prompt_records(corpus_rows, args.generation_split) if args.generation_records > 0 else []
    checkpoint_generation_records = (
        corpus_prompt_records(corpus_rows, args.checkpoint_generation_split)
        if args.checkpoint_generation_records > 0
        else []
    )

    print(f"Loading tokenizer and {args.model_name} on {device} with dtype={args.dtype}...")
    model = load_qwen_model(args.model_name, dtype, device)
    target_modules = target_modules_for_family(args.target_family)
    swapped = swap_linear_to_bitlinear(
        model,
        target_modules=target_modules,
        use_checkpoint=args.use_checkpoint,
        scaling_mode=args.scaling_mode,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
        apply_rmsnorm=args.apply_rmsnorm,
        use_dsq=args.use_dsq,
        dsq_alpha=args.dsq_alpha,
    )
    if getattr(args, "dac_report", None):
        from neuro_symbolic.qwen_surgery import apply_dac_corrections
        applied_dac = apply_dac_corrections(model, args.dac_report)
        print(f"Applied DAC bias corrections from {args.dac_report} to {applied_dac} layers.")
    set_bitlinear_lambda(model, 0.0)
    reference = evaluate_text_loss(model, eval_batches)
    teacher_cache_override = None
    if args.adapter_on_packed and args.distill_weight > 0 and args.distill_teacher_mode == "cached-lambda0":
        teacher_cache_override = build_lambda0_teacher_cache(model, train_batches)
    set_bitlinear_lambda(model, 1.0)
    zero_shot = evaluate_text_loss(model, eval_batches)
    packed_modules = 0
    if args.adapter_on_packed:
        packed_modules = pack_bitlinear_modules(
            model,
            target_modules=target_modules,
            bits=args.packed_bits,
            exclude_start_layers=args.exclude_start_layers,
            exclude_end_layers=args.exclude_end_layers,
        )

    added_adapters = add_low_rank_adapters(
        model,
        target_modules=target_modules,
        rank=args.adapter_rank,
        alpha=args.adapter_alpha,
        exclude_start_layers=args.exclude_start_layers,
        exclude_end_layers=args.exclude_end_layers,
        use_dora=args.use_dora,
        use_hgf=args.use_hgf,
    )
    trainable_tensors = freeze_non_adapter_parameters(model)
    adapter_params = collect_low_rank_adapter_parameters(model)
    optimizer = torch.optim.AdamW(adapter_params, lr=args.adapter_lr)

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

    training = run_adapter_training_steps(
        model,
        optimizer,
        train_batches,
        steps=args.steps,
        batch_size=args.batch_size,
        eval_batches=eval_batches,
        reference_loss=reference["loss"],
        zero_shot_loss=zero_shot["loss"],
        eval_checkpoint_every=args.eval_checkpoint_every,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        distill_teacher_mode=args.distill_teacher_mode,
        distill_token_mode=args.distill_token_mode,
        eval_generation_fn=eval_generation_fn,
        checkpoint_selection=args.checkpoint_selection,
        min_generation_score_to_continue=args.min_generation_score_to_continue,
        lambda_warmup_steps=args.lambda_warmup_steps,
        teacher_cache_override=teacher_cache_override,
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
    peak = cuda_memory_snapshot(device)

    # --- optional adapter save/reload proof ---
    adapter_save_reload_proof = None
    if args.adapter_save_out:
        from pathlib import Path as _Path
        save_path = _Path(args.adapter_save_out)
        save_result = save_adapter_state(model, save_path)
        # reload into a fresh copy of the compressed model for verification
        fresh_model = load_qwen_model(args.model_name, dtype, device)
        swap_linear_to_bitlinear(
            fresh_model,
            target_modules=target_modules,
            use_checkpoint=args.use_checkpoint,
            scaling_mode=args.scaling_mode,
            exclude_start_layers=args.exclude_start_layers,
            exclude_end_layers=args.exclude_end_layers,
            apply_rmsnorm=args.apply_rmsnorm,
            use_dsq=args.use_dsq,
            dsq_alpha=args.dsq_alpha,
        )
        if getattr(args, "dac_report", None):
            from neuro_symbolic.qwen_surgery import apply_dac_corrections
            apply_dac_corrections(fresh_model, args.dac_report)
        set_bitlinear_lambda(fresh_model, 1.0)
        if args.adapter_on_packed:
            pack_bitlinear_modules(
                fresh_model,
                target_modules=target_modules,
                bits=args.packed_bits,
                exclude_start_layers=args.exclude_start_layers,
                exclude_end_layers=args.exclude_end_layers,
            )
        add_low_rank_adapters(
            fresh_model,
            target_modules=target_modules,
            rank=args.adapter_rank,
            alpha=args.adapter_alpha,
            exclude_start_layers=args.exclude_start_layers,
            exclude_end_layers=args.exclude_end_layers,
            use_dora=args.use_dora,
            use_hgf=args.use_hgf,
        )
        load_result = load_adapter_state(fresh_model, save_path)
        set_bitlinear_lambda(fresh_model, 1.0)
        reload_loss = evaluate_text_loss(fresh_model, eval_batches)
        reload_delta = abs(reload_loss["loss"] - source_loss["loss"])
        adapter_save_reload_proof = {
            "save": save_result,
            "load": load_result,
            "source_loss": source_loss["loss"],
            "reload_loss": reload_loss["loss"],
            "reload_delta": reload_delta,
        }
        print(
            f"  adapter save/reload proof: "
            f"source_loss={source_loss['loss']:.4f} "
            f"reload_loss={reload_loss['loss']:.4f} "
            f"delta={reload_delta:.6f}"
        )
        del fresh_model

    peak = cuda_memory_snapshot(device)
    report = {
        "mode": "qwen-adapter-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "scaling_mode": args.scaling_mode,
        "train_objective": args.train_objective,
        "mixed_qa_ratio": args.mixed_qa_ratio if args.train_objective == "mixed-lm-qa-sft" else None,
        "adapter_rank": args.adapter_rank,
        "adapter_alpha": args.adapter_alpha,
        "adapter_lr": args.adapter_lr,
        "swapped_modules": swapped,
        "adapter_on_packed": args.adapter_on_packed,
        "packed_bits": args.packed_bits if args.adapter_on_packed else None,
        "packed_modules": packed_modules,
        "added_adapters": added_adapters,
        "trainable_adapter_tensors": trainable_tensors,
        "trainable_adapter_parameters": sum(param.numel() for param in adapter_params),
        "reference_lambda0": reference,
        "zero_shot_lambda1": zero_shot,
        "source_adapter_lambda1": source_loss,
        "source_generation_quality": source_generation,
        "quality": quality_gate_summary(reference["loss"], zero_shot["loss"], source_loss["loss"]),
        "training": training,
        "adapter_save_reload_proof": adapter_save_reload_proof,
        "stopped_early": bool(training.get("stopped_early")),
        "source_peak": peak,
    }
    print_report(report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    parser.set_defaults(use_checkpoint=True)
    parser.add_argument("--corpus-jsonl", default="benchmarks/qwen_eval_corpus_v4.jsonl")
    parser.add_argument("--train-split", choices=("train", "validation", "test"), default="train")
    parser.add_argument("--eval-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--generation-split", choices=("train", "validation", "test"), default="test")
    parser.add_argument("--generation-records", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--checkpoint-selection", choices=CHECKPOINT_SELECTION_MODES, default="generation")
    parser.add_argument("--checkpoint-generation-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--checkpoint-generation-records", type=int, default=12)
    parser.add_argument("--checkpoint-max-new-tokens", type=int, default=32)
    parser.add_argument("--train-objective", choices=TRAIN_OBJECTIVES, default="mixed-lm-qa-sft")
    parser.add_argument("--mixed-qa-ratio", type=float, default=0.67)
    parser.add_argument("--target-family", choices=tuple(TARGET_FAMILIES), default="attention_gate")
    parser.add_argument("--scaling-mode", choices=SUPPORTED_SCALING_MODES, default="mean")
    parser.add_argument("--steps", type=int, default=56)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--train-batches", type=int, default=24)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--exclude-start-layers", type=int, default=0,
                        help="Number of starting decoder layers to leave unquantized (full precision).")
    parser.add_argument("--exclude-end-layers", type=int, default=0,
                        help="Number of ending decoder layers to leave unquantized (full precision).")
    parser.add_argument("--adapter-rank", type=int, default=4)
    parser.add_argument("--adapter-alpha", type=float, default=8.0)
    parser.add_argument("--adapter-lr", type=float, default=0.0005)
    parser.add_argument("--eval-checkpoint-every", type=int, default=28)
    parser.add_argument("--distill-weight", type=float, default=0.5)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--distill-teacher-mode", choices=SUPPORTED_DISTILL_TEACHER_MODES, default="cached-lambda0")
    parser.add_argument("--distill-token-mode", choices=SUPPORTED_DISTILL_TOKEN_MODES, default="context")
    parser.add_argument("--json-out", default=None)
    parser.add_argument(
        "--adapter-save-out",
        default=None,
        help="If set, save the best adapter state to this path and prove save/reload loss equivalence.",
    )
    parser.add_argument(
        "--min-generation-score-to-continue",
        type=float,
        default=0.0,
        dest="min_generation_score_to_continue",
        help="If > 0, report stopped_early=True when best checkpoint generation score is below this threshold.",
    )
    parser.add_argument(
        "--apply-rmsnorm",
        action="store_true",
        help="If set, apply RMSNorm immediately preceding BitLinear projections.",
    )
    parser.add_argument(
        "--lambda-warmup-steps",
        type=int,
        default=0,
        help="Number of steps over which lambda_t is warmed up from 0.0 to 1.0. 0 means always 1.0.",
    )
    parser.add_argument(
        "--adapter-on-packed",
        action="store_true",
        help="Pack BitLinear targets first, then train plain LoRA adapters on the packed base.",
    )
    parser.add_argument(
        "--packed-bits",
        type=int,
        choices=(1, 2),
        default=2,
        help="Packed base representation to use with --adapter-on-packed: 1 for ternary, 2 for 2-bit.",
    )
    parser.add_argument(
        "--use-dora",
        action="store_true",
        help="If set, use weight-decomposed low-rank adaptation (DoRA) for adapter wrappers.",
    )
    parser.add_argument(
        "--use-hgf",
        action="store_true",
        help="If set, use Hybrid Gated Flow (HGF) learnable gates for adapter routing.",
    )
    parser.add_argument(
        "--use-dsq",
        action="store_true",
        help="If set, apply Dual-Scale Quantization (DSQ) preconditioning to MLP down-projections.",
    )
    parser.add_argument(
        "--dsq-alpha",
        type=float,
        default=0.5,
        help="Migration parameter alpha for DSQ per-channel scaling.",
    )
    parser.add_argument(
        "--dac-report",
        default=None,
        help="Path to activation_shift_report.json for Deviation-Aware Correction (DAC) bias offset.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_adapter_smoke(args)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
        print(f"JSON report written to {out_path}")


if __name__ == "__main__":
    main()
