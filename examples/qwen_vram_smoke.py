"""
Qwen3-0.6B VRAM accounting and tiny block-cycling training smoke.

This script intentionally does not measure quality. It verifies the next
engineering gate: load the real Qwen checkpoint, swap the target projections to
BitLinear, freeze non-BitLinear parameters, collect one optimizer block per
decoder layer, initialize BlockCyclingOptimizer, and optionally run a tiny
forward/backward smoke under a VRAM budget.
"""
from __future__ import annotations

import argparse
import json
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


def lambda_schedule(step: int, steps: int, start: float, end: float) -> float:
    if steps <= 1:
        return end
    frac = step / (steps - 1)
    return start + (end - start) * frac


def run_tiny_training_steps(
    model: nn.Module,
    setup: QwenBlockCyclingSetup,
    input_ids: torch.Tensor,
    *,
    steps: int,
    rotate_every: int,
    lambda_start: float,
    lambda_end: float,
) -> dict[str, object]:
    hooks = register_block_cycling_hooks(setup.blocks, setup.optimizer)
    losses: list[float] = []
    start = time.perf_counter()

    try:
        model.train()
        for step in range(steps):
            block_idx = (step // rotate_every) % len(setup.blocks)
            if setup.optimizer.active_block_idx != block_idx:
                setup.optimizer.set_active_block(block_idx)

            lam = lambda_schedule(step, steps, lambda_start, lambda_end)
            set_bitlinear_lambda(model, lam)

            out = model(input_ids=input_ids, labels=input_ids)
            out.loss.backward()
            losses.append(float(out.loss.detach().cpu()))

            print(
                f"  step={step + 1}/{steps} "
                f"active_block={setup.optimizer.active_block_idx} "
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


def write_json_report(report: dict[str, object], path: str | None) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "train-smoke"), default="dry-run")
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
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "dry-run":
        report = run_dry_run(args)
    else:
        report = run_train_smoke(args)
    write_json_report(report, args.json_out)


if __name__ == "__main__":
    main()
