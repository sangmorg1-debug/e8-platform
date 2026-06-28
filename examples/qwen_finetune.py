"""
Phase 2 of ROADMAP.md: real fine-tuning gate for the BitLinear-swapped
Qwen3-0.6B (see qwen_integration.py for Phase 1, which this imports).

Trains on real text (WikiText-2) with a gradual lambda_t ramp (0 -> 1 across
training, matching the "gentle coaxing" idea from the BitDistill literature
in ROADMAP.md - jumping straight to lambda=1 with zero training is the
catastrophic-collapse failure mode Phase 1 already demonstrated). Compares
the old per-parameter-always-active optimizer scheme against the corrected
BlockCyclingOptimizer with real rotation, on peak VRAM and recovered quality.

Only the 196 swapped BitLinear weights are trained; embeddings/lm_head
(tied, excluded from quantization per the topological-exclusion rule) and
the architecture's own norm layers are frozen, to isolate exactly what this
project's stack is responsible for.
"""
import sys
import time
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BREADOptimizer,
    BitLinear,
    BlockCyclingOptimizer,
    collect_bitlinear_layer_blocks,
    register_layer_wise_optimizer_hooks,
    register_block_cycling_hooks,
    apply_lcsb_wrappers,
    set_bitlinear_lambda,
    set_active_lcsb_block,
    swap_linear_to_bitlinear,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
TARGET_FAMILIES = {
    "all": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "mlp": ("gate_proj", "up_proj", "down_proj"),
    "qkv": ("k_proj", "q_proj", "v_proj"),
    "attention_gate": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"),
}
SEQ_LEN = 128
BATCH_SIZE = 2
TRAIN_STEPS = 120
ROTATE_EVERY_N_STEPS = 3


def build_chunks(tokenizer, texts, seq_len, max_chunks):
    ids = []
    for t in texts:
        if t.strip():
            ids.extend(tokenizer(t, add_special_tokens=False)["input_ids"])
        if len(ids) >= seq_len * max_chunks:
            break
    n_chunks = len(ids) // seq_len
    ids = ids[: n_chunks * seq_len]
    return torch.tensor(ids, dtype=torch.long).view(-1, seq_len)[:max_chunks]


@torch.no_grad()
def evaluate_perplexity(model, eval_chunks, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    for i in range(0, eval_chunks.size(0), 8):
        batch = eval_chunks[i:i + 8].to(device)
        out = model(input_ids=batch, labels=batch)
        n_tok = batch.numel()
        total_loss += out.loss.item() * n_tok
        total_tokens += n_tok
    return torch.exp(torch.tensor(total_loss / total_tokens)).item()


def freeze_non_bitlinear(model):
    for p in model.parameters():
        p.requires_grad = False
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.weight.requires_grad = True


def lambda_schedule(step, total_steps):
    return min(1.0, step / max(1, total_steps - 1))


def run_training(model, train_chunks, optimizer_setup_fn, device, label):
    optimizers_obj, hooks, on_step_start = optimizer_setup_fn(model)

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model.train()
    start = time.perf_counter()
    losses = []
    n_train = train_chunks.size(0)
    for step in range(TRAIN_STEPS):
        if on_step_start is not None:
            on_step_start(step)
        set_bitlinear_lambda(model, lambda_schedule(step, TRAIN_STEPS))

        idx = torch.randint(0, n_train, (BATCH_SIZE,))
        batch = train_chunks[idx].to(device)

        out = model(input_ids=batch, labels=batch)
        out.loss.backward()
        # BitLinear weight grads are stepped + cleared inline by hooks during backward().
        losses.append(out.loss.item())

        if step % 50 == 0 or step == TRAIN_STEPS - 1:
            print(f"  [{label}] step {step}/{TRAIN_STEPS}  loss={out.loss.item():.4f}  "
                  f"lambda={lambda_schedule(step, TRAIN_STEPS):.2f}")

    elapsed = time.perf_counter() - start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024)

    for h in hooks:
        h.remove()

    return {"elapsed": elapsed, "peak_vram_mb": peak_vram, "final_loss": losses[-1]}


def old_scheme_setup(model):
    bit_params = [m.weight for m in model.modules() if isinstance(m, BitLinear)]
    optimizers_dict = {}
    for p in bit_params:
        opt = BREADOptimizer([p], lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
        opt.set_active_params([p])
        optimizers_dict[p] = opt
    hooks = register_layer_wise_optimizer_hooks(model, optimizers_dict)
    return optimizers_dict, hooks, None


def _require_bitlinear_blocks(blocks):
    if not blocks:
        raise ValueError(
            "No BitLinear layer blocks found. Check --target-family and boundary "
            "exclusions; at least one swapped decoder layer is required."
        )


def block_cycling_setup(model):
    blocks = collect_bitlinear_layer_blocks(model)
    _require_bitlinear_blocks(blocks)
    optimizer = BlockCyclingOptimizer(blocks, lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
    optimizer.set_active_block(0)
    hooks = register_block_cycling_hooks(blocks, optimizer)
    n_blocks = len(blocks)

    def on_step_start(step):
        if step % ROTATE_EVERY_N_STEPS == 0:
            optimizer.set_active_block((step // ROTATE_EVERY_N_STEPS) % n_blocks)

    return optimizer, hooks, on_step_start


def block_cycling_lcsb_setup(model, exclude_start_layers=0):
    # Apply LCSB wrappers in-place
    lcsb_wrappers = apply_lcsb_wrappers(model)

    blocks = collect_bitlinear_layer_blocks(model)
    _require_bitlinear_blocks(blocks)

    optimizer = BlockCyclingOptimizer(blocks, lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
    optimizer.set_active_block(0)
    set_active_lcsb_block(lcsb_wrappers, exclude_start_layers)
    hooks = register_block_cycling_hooks(blocks, optimizer)
    n_blocks = len(blocks)

    def on_step_start(step):
        if step % ROTATE_EVERY_N_STEPS == 0:
            active_idx = (step // ROTATE_EVERY_N_STEPS) % n_blocks
            optimizer.set_active_block(active_idx)
            set_active_lcsb_block(lcsb_wrappers, exclude_start_layers + active_idx)

    return optimizer, hooks, on_step_start


def fresh_model(device, target_modules=None, exclude_start_layers=0, exclude_end_layers=0):
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME, dtype=torch.float32).to(device)
    swap_kwargs = {
        "use_checkpoint": True,
        "exclude_start_layers": exclude_start_layers,
        "exclude_end_layers": exclude_end_layers,
    }
    if target_modules is not None:
        swap_kwargs["target_modules"] = target_modules
    swap_linear_to_bitlinear(model, **swap_kwargs)
    freeze_non_bitlinear(model)
    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}\n")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    print("Loading WikiText-2...")
    ds = load_dataset("wikitext", "wikitext-2-raw-v1")
    train_chunks = build_chunks(tokenizer, ds["train"]["text"], SEQ_LEN, max_chunks=2000)
    eval_chunks = build_chunks(tokenizer, ds["test"]["text"], SEQ_LEN, max_chunks=80)
    print(f"Train chunks: {train_chunks.shape}   Eval chunks: {eval_chunks.shape}")

    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120, help="Number of training steps")
    parser.add_argument("--run-old", action="store_true", help="Run the slow old per-parameter scheme")
    parser.add_argument("--target-family", choices=list(TARGET_FAMILIES.keys()), default="all")
    parser.add_argument("--exclude-start-layers", type=int, default=0)
    parser.add_argument("--exclude-end-layers", type=int, default=0)
    args_cli = parser.parse_args()

    global TRAIN_STEPS
    TRAIN_STEPS = args_cli.steps
    target_modules = TARGET_FAMILIES[args_cli.target_family]

    results = {}

    print("\n=== Baseline: lambda=0 (no quantization, no fine-tuning) ===")
    model = fresh_model(
        device,
        target_modules=target_modules,
        exclude_start_layers=args_cli.exclude_start_layers,
        exclude_end_layers=args_cli.exclude_end_layers,
    )
    set_bitlinear_lambda(model, 0.0)
    results["baseline_no_quant"] = evaluate_perplexity(model, eval_chunks, device)
    print(f"Perplexity: {results['baseline_no_quant']:.2f}")
    del model
    torch.cuda.empty_cache()

    print("\n=== Baseline: lambda=1, zero-shot, no fine-tuning ===")
    model = fresh_model(
        device,
        target_modules=target_modules,
        exclude_start_layers=args_cli.exclude_start_layers,
        exclude_end_layers=args_cli.exclude_end_layers,
    )
    set_bitlinear_lambda(model, 1.0)
    results["baseline_zero_shot_quant"] = evaluate_perplexity(model, eval_chunks, device)
    print(f"Perplexity: {results['baseline_zero_shot_quant']:.2f}")
    del model
    torch.cuda.empty_cache()

    if args_cli.run_old:
        print("\n=== Fine-tuning with OLD per-parameter optimizer scheme ===")
        model = fresh_model(
            device,
            target_modules=target_modules,
            exclude_start_layers=args_cli.exclude_start_layers,
            exclude_end_layers=args_cli.exclude_end_layers,
        )
        old_stats = run_training(model, train_chunks, old_scheme_setup, device, "old-scheme")
        set_bitlinear_lambda(model, 1.0)
        results["old_scheme_finetuned"] = evaluate_perplexity(model, eval_chunks, device)
        results["old_scheme_stats"] = old_stats
        print(f"Perplexity after fine-tuning: {results['old_scheme_finetuned']:.2f}")
        print(f"Peak VRAM: {old_stats['peak_vram_mb']:.2f} MB   Time: {old_stats['elapsed']:.1f}s")
        del model
        torch.cuda.empty_cache()
    else:
        results["old_scheme_finetuned"] = float("nan")
        old_stats = {"peak_vram_mb": float("nan"), "elapsed": float("nan")}

    print("\n=== Fine-tuning with BlockCyclingOptimizer (real rotation) ===")
    model = fresh_model(
        device,
        target_modules=target_modules,
        exclude_start_layers=args_cli.exclude_start_layers,
        exclude_end_layers=args_cli.exclude_end_layers,
    )
    bc_stats = run_training(model, train_chunks, block_cycling_setup, device, "block-cycling")
    set_bitlinear_lambda(model, 1.0)
    results["block_cycling_finetuned"] = evaluate_perplexity(model, eval_chunks, device)
    results["block_cycling_stats"] = bc_stats
    print(f"Perplexity after fine-tuning: {results['block_cycling_finetuned']:.2f}")
    print(f"Peak VRAM: {bc_stats['peak_vram_mb']:.2f} MB   Time: {bc_stats['elapsed']:.1f}s")
    del model
    torch.cuda.empty_cache()

    print("\n=== Fine-tuning with BlockCyclingOptimizer + LCSB (selective backprop) ===")
    model = fresh_model(
        device,
        target_modules=target_modules,
        exclude_start_layers=args_cli.exclude_start_layers,
        exclude_end_layers=args_cli.exclude_end_layers,
    )
    lcsb_stats = run_training(
        model,
        train_chunks,
        lambda m: block_cycling_lcsb_setup(m, exclude_start_layers=args_cli.exclude_start_layers),
        device,
        "block-cycling-lcsb",
    )
    set_bitlinear_lambda(model, 1.0)
    results["lcsb_finetuned"] = evaluate_perplexity(model, eval_chunks, device)
    results["lcsb_stats"] = lcsb_stats
    print(f"Perplexity after fine-tuning: {results['lcsb_finetuned']:.2f}")
    print(f"Peak VRAM: {lcsb_stats['peak_vram_mb']:.2f} MB   Time: {lcsb_stats['elapsed']:.1f}s")
    del model
    torch.cuda.empty_cache()

    print("\n" + "=" * 110)
    print("PHASE 2 RESULTS")
    print("=" * 110)
    print(f"{'Configuration':<50} | {'Perplexity':<12} | {'Peak VRAM (MB)':<15} | {'Time (s)':<12}")
    print("-" * 110)
    print(f"{'Frozen, lambda=0 (no quant, reference)':<50} | {results['baseline_no_quant']:<12.2f} | {'-':<15} | {'-':<12}")
    print(f"{'Frozen, lambda=1, zero-shot (no fine-tune)':<50} | {results['baseline_zero_shot_quant']:<12.2f} | {'-':<15} | {'-':<12}")
    print(f"{'Fine-tuned, OLD per-parameter scheme':<50} | {results['old_scheme_finetuned']:<12.2f} | {old_stats['peak_vram_mb']:<15.2f} | {old_stats['elapsed']:<12.1f}")
    print(f"{'Fine-tuned, BlockCyclingOptimizer (rotation)':<50} | {results['block_cycling_finetuned']:<12.2f} | {bc_stats['peak_vram_mb']:<15.2f} | {bc_stats['elapsed']:<12.1f}")
    print(f"{'Fine-tuned, BlockCyclingOptimizer + LCSB':<50} | {results['lcsb_finetuned']:<12.2f} | {lcsb_stats['peak_vram_mb']:<15.2f} | {lcsb_stats['elapsed']:<12.1f}")
    print("=" * 110)

    # VRAM check excludes the slow old scheme if not run
    tested_vram = [bc_stats["peak_vram_mb"], lcsb_stats["peak_vram_mb"]]
    if args_cli.run_old:
        tested_vram.append(old_stats["peak_vram_mb"])
    gate_vram = max(tested_vram) < 6144
    gate_quality_bc = results["block_cycling_finetuned"] < results["baseline_zero_shot_quant"]
    gate_quality_lcsb = results["lcsb_finetuned"] < results["baseline_zero_shot_quant"]
    print(f"\nGate - runs under 6GB VRAM: {'PASS' if gate_vram else 'FAIL'}")
    print(f"Gate - block-cycling beats zero-shot quant baseline: {'PASS' if gate_quality_bc else 'FAIL'}")
    print(f"Gate - block-cycling + LCSB beats zero-shot quant baseline: {'PASS' if gate_quality_lcsb else 'FAIL'}")


if __name__ == "__main__":
    main()
