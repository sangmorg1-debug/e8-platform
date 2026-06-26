"""
Qwen3-0.6B VRAM accounting and tiny block-cycling training smoke.

The default modes verify the next engineering gate: load the real Qwen
checkpoint, swap the target projections to BitLinear, freeze non-BitLinear
parameters, collect one optimizer block per decoder layer, initialize
BlockCyclingOptimizer, and optionally run a tiny forward/backward smoke under a
VRAM budget. The quality-smoke mode adds a deliberately tiny real-text check:
compare lambda=0 reference loss, zero-shot ternary loss, and short ramp-training
loss on local text chunks.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BitLinear,
    BlockCyclingOptimizer,
    collect_bitlinear_layer_blocks,
    register_block_cycling_hooks,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"
VRAM_BUDGET_MB = 6144.0
DEFAULT_QUALITY_TEXTS = [
    "Project N studies whether ternary BitLinear weights can make language model fine tuning fit on consumer GPUs.",
    "The experiment keeps embeddings and the language modeling head in full precision while projection matrices are compressed.",
    "Block cycling trains one transformer layer at a time and evicts optimizer momentum state when the active layer changes.",
    "The quality gate compares continuous weights, zero shot ternary weights, and a very short real text training run.",
    "A useful smoke test should report honest losses even when a tiny run does not recover model quality.",
    "The goal is not to prove convergence in one minute, but to catch broken gradients, memory spikes, and impossible baselines.",
]


@dataclass
class QwenBlockCyclingSetup:
    swapped_modules: int
    blocks: list[list[nn.Parameter]]
    optimizer: BlockCyclingOptimizer
    total_parameters: int
    trainable_parameters: int
    trainable_parameter_tensors: int

    def summary(self) -> dict[str, int]:
        return {
            "swapped_modules": self.swapped_modules,
            "blocks": len(self.blocks),
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "trainable_parameter_tensors": self.trainable_parameter_tensors,
        }


def freeze_non_bitlinear(model: nn.Module) -> None:
    """Freeze the base model and leave only BitLinear-local params trainable."""
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, BitLinear):
            for param in module.parameters(recurse=False):
                param.requires_grad = True


def prepare_qwen_for_block_cycling(
    model: nn.Module,
    *,
    use_checkpoint: bool = True,
    lambda_value: float = 0.0,
    lr: float = 1e-3,
    inactive_lr: float = 1e-5,
) -> QwenBlockCyclingSetup:
    """Prepare a Qwen/Llama-shaped model for one-block-at-a-time training."""
    swapped = swap_linear_to_bitlinear(model, use_checkpoint=use_checkpoint)
    freeze_non_bitlinear(model)
    set_bitlinear_lambda(model, lambda_value)

    blocks = collect_bitlinear_layer_blocks(model)
    if not blocks:
        raise ValueError("No BitLinear decoder-layer blocks were found after Qwen surgery.")

    optimizer = BlockCyclingOptimizer(blocks, lr=lr, inactive_lr=inactive_lr, update_type="signSGD")
    optimizer.set_active_block(0)

    return QwenBlockCyclingSetup(
        swapped_modules=swapped,
        blocks=blocks,
        optimizer=optimizer,
        total_parameters=sum(param.numel() for param in model.parameters()),
        trainable_parameters=sum(param.numel() for param in model.parameters() if param.requires_grad),
        trainable_parameter_tensors=sum(1 for param in model.parameters() if param.requires_grad),
    )


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def cuda_memory_snapshot(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }

    torch.cuda.synchronize(device)
    return {
        "allocated_mb": torch.cuda.memory_allocated(device) / (1024 * 1024),
        "reserved_mb": torch.cuda.memory_reserved(device) / (1024 * 1024),
        "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
        "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 * 1024),
    }


def load_qwen_model(model_name: str, dtype: torch.dtype, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)


def make_random_batch(model: nn.Module, batch_size: int, seq_len: int, device: torch.device, seed: int) -> torch.Tensor:
    vocab_size = int(model.config.vocab_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randint(0, vocab_size, (batch_size, seq_len), generator=generator, device=device)


def load_quality_texts(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_QUALITY_TEXTS

    text = Path(path).read_text(encoding="utf-8")
    chunks = [line.strip() for line in text.splitlines() if line.strip()]
    return chunks if chunks else [text]


def build_text_batches(tokenizer, texts: list[str], seq_len: int, max_batches: int, device: torch.device) -> torch.Tensor:
    token_ids: list[int] = []
    target_tokens = seq_len * max_batches
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded["input_ids"])
        if len(token_ids) >= target_tokens:
            break

    if len(token_ids) < target_tokens:
        raise ValueError(
            f"Not enough tokenized text for {max_batches} batches of seq_len={seq_len}: "
            f"got {len(token_ids)} tokens, need {target_tokens}."
        )

    return torch.tensor(token_ids[:target_tokens], dtype=torch.long, device=device).view(max_batches, seq_len)


def lambda_schedule(step: int, steps: int, start: float, end: float) -> float:
    if steps <= 1:
        return end
    frac = step / (steps - 1)
    return start + (end - start) * frac


def select_cyclic_batch(batches: torch.Tensor, step: int, batch_size: int) -> tuple[torch.Tensor, list[int]]:
    if batches.dim() == 1:
        batches = batches.unsqueeze(0)
    if batches.size(0) == 0:
        raise ValueError("Cannot select from an empty batch pool.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    start_idx = (step * batch_size) % batches.size(0)
    indices = [(start_idx + offset) % batches.size(0) for offset in range(batch_size)]
    index_tensor = torch.tensor(indices, dtype=torch.long, device=batches.device)
    return batches.index_select(0, index_tensor), indices


@torch.no_grad()
def evaluate_text_loss(model: nn.Module, batches: torch.Tensor) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    total_tokens = 0
    weighted_loss = 0.0

    for row in batches:
        input_ids = row.unsqueeze(0)
        out = model(input_ids=input_ids, labels=input_ids)
        loss = float(out.loss.detach().cpu())
        losses.append(loss)
        tokens = int(input_ids.numel())
        weighted_loss += loss * tokens
        total_tokens += tokens

    mean_loss = weighted_loss / max(1, total_tokens)
    return {
        "loss": mean_loss,
        "perplexity": float(torch.exp(torch.tensor(mean_loss)).item()),
        "batches": len(losses),
        "tokens": total_tokens,
    }


def quality_gate_summary(reference_loss: float, zero_shot_loss: float, trained_loss: float) -> dict[str, object]:
    zero_delta = zero_shot_loss - reference_loss
    trained_delta = trained_loss - reference_loss
    recovered = (zero_shot_loss - trained_loss) / zero_delta if zero_delta > 0 else 0.0
    return {
        "zero_shot_loss_delta": zero_delta,
        "trained_loss_delta": trained_delta,
        "zero_shot_regressed_vs_reference": zero_shot_loss > reference_loss,
        "trained_beats_zero_shot": trained_loss < zero_shot_loss,
        "trained_beats_reference": trained_loss < reference_loss,
        "recovered_zero_shot_regression_fraction": recovered,
    }


def run_tiny_training_steps(
    model: nn.Module,
    setup: QwenBlockCyclingSetup,
    batch_pool: torch.Tensor,
    *,
    steps: int,
    rotate_every: int,
    batch_size: int,
    lambda_start: float,
    lambda_end: float,
) -> dict[str, object]:
    hooks = register_block_cycling_hooks(setup.blocks, setup.optimizer)
    losses: list[float] = []
    batch_indices_seen: list[list[int]] = []
    start = time.perf_counter()

    try:
        model.train()
        for step in range(steps):
            block_idx = (step // rotate_every) % len(setup.blocks)
            if setup.optimizer.active_block_idx != block_idx:
                setup.optimizer.set_active_block(block_idx)

            lam = lambda_schedule(step, steps, lambda_start, lambda_end)
            set_bitlinear_lambda(model, lam)

            input_ids, batch_indices = select_cyclic_batch(batch_pool, step, batch_size)
            out = model(input_ids=input_ids, labels=input_ids)
            out.loss.backward()
            losses.append(float(out.loss.detach().cpu()))
            batch_indices_seen.append(batch_indices)

            print(
                f"  step={step + 1}/{steps} "
                f"active_block={setup.optimizer.active_block_idx} "
                f"batch_indices={batch_indices} "
                f"lambda={lam:.3f} loss={losses[-1]:.4f}"
            )
    finally:
        for hook in hooks:
            hook.remove()

    elapsed = time.perf_counter() - start
    return {
        "steps": steps,
        "elapsed_seconds": elapsed,
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "batch_indices_seen": batch_indices_seen,
        "optimizer_state_entries": len(setup.optimizer.state),
    }


def print_report(report: dict[str, object]) -> None:
    print("\n" + "=" * 88)
    print("QWEN VRAM SMOKE REPORT")
    print("=" * 88)
    for key, value in report.items():
        if isinstance(value, dict):
            print(f"{key}:")
            for inner_key, inner_value in value.items():
                if isinstance(inner_value, float):
                    print(f"  {inner_key}: {inner_value:.2f}")
                else:
                    print(f"  {inner_key}: {inner_value}")
        else:
            print(f"{key}: {value}")
    print("=" * 88)


def json_safe_report(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe_report(inner_value) for key, inner_value in value.items()}
    if isinstance(value, list):
        return [json_safe_report(item) for item in value]
    return value


def write_json_report(report: dict[str, object], path: str | None) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"JSON report written to {out_path}")


def run_dry_run(args) -> dict[str, object]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading {args.model_name} on {device} with dtype={args.dtype}...")
    model = load_qwen_model(args.model_name, dtype, device)
    after_load = cuda_memory_snapshot(device)

    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=args.lambda_start,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
    )
    after_setup = cuda_memory_snapshot(device)

    report = {
        "mode": "dry-run",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "budget_mb": args.budget_mb,
        "under_budget": after_setup["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "after_load": after_load,
        "after_setup": after_setup,
    }
    print_report(report)
    return report


def run_train_smoke(args) -> dict[str, object]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading {args.model_name} on {device} with dtype={args.dtype}...")
    model = load_qwen_model(args.model_name, dtype, device)
    after_load = cuda_memory_snapshot(device)

    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=args.lambda_start,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
    )
    after_setup = cuda_memory_snapshot(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("Running tiny random-token training smoke...")
    input_ids = make_random_batch(model, args.batch_size, args.seq_len, device, args.seed)
    training = run_tiny_training_steps(
        model,
        setup,
        input_ids,
        steps=args.steps,
        rotate_every=args.rotate_every,
        batch_size=args.batch_size,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
    )
    after_training = cuda_memory_snapshot(device)

    report = {
        "mode": "train-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "budget_mb": args.budget_mb,
        "under_budget": after_training["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "training": training,
        "after_load": after_load,
        "after_setup": after_setup,
        "after_training": after_training,
    }
    print_report(report)
    return report


def run_quality_smoke(args) -> dict[str, object]:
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
    after_load = cuda_memory_snapshot(device)

    texts = load_quality_texts(args.quality_text)
    train_batches = build_text_batches(tokenizer, texts, args.seq_len, args.train_batches, device)
    eval_batches = build_text_batches(tokenizer, list(reversed(texts)), args.seq_len, args.eval_batches, device)

    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=0.0,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
    )
    after_setup = cuda_memory_snapshot(device)

    print("Evaluating lambda=0 continuous-reference loss...")
    set_bitlinear_lambda(model, 0.0)
    reference = evaluate_text_loss(model, eval_batches)

    print("Evaluating lambda=1 zero-shot ternary loss...")
    set_bitlinear_lambda(model, 1.0)
    zero_shot = evaluate_text_loss(model, eval_batches)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("Running short real-text lambda-ramp training smoke...")
    training = run_tiny_training_steps(
        model,
        setup,
        train_batches,
        steps=args.steps,
        rotate_every=args.rotate_every,
        batch_size=args.batch_size,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
    )

    print("Evaluating post-training loss at lambda_end...")
    set_bitlinear_lambda(model, args.lambda_end)
    trained = evaluate_text_loss(model, eval_batches)
    after_training = cuda_memory_snapshot(device)

    quality = quality_gate_summary(reference["loss"], zero_shot["loss"], trained["loss"])
    report = {
        "mode": "quality-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "train_batches": args.train_batches,
        "eval_batches": args.eval_batches,
        "budget_mb": args.budget_mb,
        "under_budget": after_training["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "reference_lambda0": reference,
        "zero_shot_lambda1": zero_shot,
        "trained_lambda_end": trained,
        "quality": quality,
        "training": training,
        "after_load": after_load,
        "after_setup": after_setup,
        "after_training": after_training,
    }
    print_report(report)
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "train-smoke", "quality-smoke"), default="dry-run")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--budget-mb", type=float, default=VRAM_BUDGET_MB)
    parser.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    parser.set_defaults(use_checkpoint=True)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--inactive-lr", type=float, default=1e-5)
    parser.add_argument("--lambda-start", type=float, default=0.0)
    parser.add_argument("--lambda-end", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--rotate-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quality-text", default=None)
    parser.add_argument("--train-batches", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "dry-run":
        report = run_dry_run(args)
    elif args.mode == "train-smoke":
        report = run_train_smoke(args)
    else:
        report = run_quality_smoke(args)
    write_json_report(report, args.json_out)


if __name__ == "__main__":
    main()
