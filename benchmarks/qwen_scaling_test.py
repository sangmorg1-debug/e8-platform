"""
Phase 3 of ROADMAP.md: memory-bound scaling validation at Qwen3-0.6B's real
depth (28 layers), using the actual model's real per-layer shapes (GQA with
16Q/8KV heads, head_dim=128, SwiGLU MLP at intermediate_size=3072) instead of
the synthetic uniform BitLinear stack from benchmarks/scaling_test.py.

Truncates the real Qwen3-0.6B to N layers for several depths, swaps to
BitLinear (use_checkpoint=True, matching real production usage), and
measures peak VRAM for one forward+backward+optimizer-step under both the
old per-parameter-always-active scheme and the corrected BlockCyclingOptimizer.
"""
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModelForCausalLM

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
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)

MODEL_NAME = "Qwen/Qwen3-0.6B"
DEVICE = torch.device("cuda")
BATCH_SIZE = 2
SEQ_LEN = 64


def peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def build_truncated_model(n_layers: int, use_checkpoint: bool) -> nn.Module:
    # Construct only N layers directly from the real config's shapes - never
    # materialize the full 28-layer pretrained checkpoint just to truncate it
    # afterward (that was polluting the depth measurement with a constant
    # ~2.3GB load spike, and repeating it 10x was the actual OOM cause).
    config = AutoConfig.from_pretrained(MODEL_NAME)
    config.num_hidden_layers = n_layers
    model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).to(DEVICE)
    swap_linear_to_bitlinear(model, use_checkpoint=use_checkpoint)
    for p in model.parameters():
        p.requires_grad = False
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.weight.requires_grad = True
    set_bitlinear_lambda(model, 0.5)
    return model


def run_old_scheme(n_layers: int) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_truncated_model(n_layers, use_checkpoint=True)

    bit_params = [m.weight for m in model.modules() if isinstance(m, BitLinear)]
    optimizers_dict = {}
    for p in bit_params:
        opt = BREADOptimizer([p], lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
        opt.set_active_params([p])
        optimizers_dict[p] = opt
    hooks = register_layer_wise_optimizer_hooks(model, optimizers_dict)

    batch = torch.randint(0, model.config.vocab_size, (BATCH_SIZE, SEQ_LEN), device=DEVICE)
    out = model(input_ids=batch, labels=batch)
    out.loss.backward()

    peak = peak_mb()
    for h in hooks:
        h.remove()
    del model, optimizers_dict, batch, out
    torch.cuda.empty_cache()
    return peak


def run_block_cycling(n_layers: int) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model = build_truncated_model(n_layers, use_checkpoint=True)

    blocks = collect_bitlinear_layer_blocks(model)
    optimizer = BlockCyclingOptimizer(blocks, lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
    optimizer.set_active_block(0)
    hooks = register_block_cycling_hooks(blocks, optimizer)

    batch = torch.randint(0, model.config.vocab_size, (BATCH_SIZE, SEQ_LEN), device=DEVICE)
    out = model(input_ids=batch, labels=batch)
    out.loss.backward()

    peak = peak_mb()
    for h in hooks:
        h.remove()
    del model, optimizer, batch, out
    torch.cuda.empty_cache()
    return peak


def main():
    depths = [2, 4, 8, 16, 28]
    print(f"{'n_layers':<10} | {'Old scheme (MB)':<18} | {'Block-cycling (MB)':<18}")
    print("-" * 55)
    old_results, bc_results = [], []
    for n in depths:
        old_peak = run_old_scheme(n)
        bc_peak = run_block_cycling(n)
        old_results.append(old_peak)
        bc_results.append(bc_peak)
        print(f"{n:<10} | {old_peak:<18.2f} | {bc_peak:<18.2f}")

    print("\n" + "=" * 55)
    print(f"Old scheme growth (2->28 layers): {old_results[-1] / old_results[0]:.2f}x")
    print(f"Block-cycling growth (2->28 layers): {bc_results[-1] / bc_results[0]:.2f}x")
    print(f"At 28 layers: old={old_results[-1]:.0f}MB  block-cycling={bc_results[-1]:.0f}MB  "
          f"(6GB budget = 6144MB)")
    print("=" * 55)


if __name__ == "__main__":
    main()
