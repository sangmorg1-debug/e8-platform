"""
Tests the actual headline claim from the original research report: that
post-accumulate-grad hooks bound peak VRAM to a single layer, independent of
model depth. Varies n_layers while holding d_model fixed and measures peak
VRAM for both the baseline (full-graph AdamW) and the optimized
(BitLinear + BREAD + layer-wise hooks) pipeline.

Important nuance the claim glosses over: the hooks free gradients and
optimizer state as soon as each layer's gradient is computed, but they do
NOT free forward activations - those are still retained by autograd for the
full backward pass. So this should isolate whether "VRAM stays flat" holds
for the whole pipeline, or only for the optimizer-state slice of it.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_symbolic import (
    BitLinear,
    BlockCyclingOptimizer,
    register_block_cycling_hooks,
    FusedLinearCrossEntropy,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
D_MODEL = 256
VOCAB = 5000
BATCH_SIZE = 16
SEQ_LEN = 128


def peak_mb() -> float:
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def run_baseline(n_layers: int) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    layers = nn.ModuleList([nn.Linear(D_MODEL, D_MODEL, bias=False) for _ in range(n_layers)]).to(DEVICE)
    head = nn.Linear(D_MODEL, VOCAB, bias=False).to(DEVICE)
    optimizer = torch.optim.AdamW(list(layers.parameters()) + list(head.parameters()), lr=1e-3)

    x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL, device=DEVICE)
    targets = torch.randint(0, VOCAB, (BATCH_SIZE * SEQ_LEN,), device=DEVICE)

    for layer in layers:
        x = layer(x)
    logits = head(x).view(-1, VOCAB)
    loss = F.cross_entropy(logits, targets)
    loss.backward()
    optimizer.step()

    peak = peak_mb()
    del layers, head, optimizer, x, logits, loss
    torch.cuda.empty_cache()
    return peak


def run_optimized(n_layers: int) -> float:
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    layers = nn.ModuleList(
        [BitLinear(D_MODEL, D_MODEL, bias=False, use_checkpoint=True) for _ in range(n_layers)]
    ).to(DEVICE)
    head = FusedLinearCrossEntropy(D_MODEL, VOCAB, bias=False).to(DEVICE)

    # One block per layer plus one for the head. Only the active block's
    # Adam momentum is ever allocated - this is what bounds optimizer-state
    # VRAM to a single block instead of letting it grow with n_layers.
    blocks = [list(layer.parameters()) for layer in layers] + [list(head.parameters())]
    optimizer = BlockCyclingOptimizer(blocks, lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
    optimizer.set_active_block(0)
    hooks = register_block_cycling_hooks(blocks, optimizer)

    x = torch.randn(BATCH_SIZE, SEQ_LEN, D_MODEL, device=DEVICE)
    targets = torch.randint(0, VOCAB, (BATCH_SIZE, SEQ_LEN), device=DEVICE)

    for layer in layers:
        x = layer(x)
    loss = head(x, targets)
    loss.backward()

    peak = peak_mb()

    for h in hooks:
        h.remove()
    del layers, head, optimizer, x, loss
    torch.cuda.empty_cache()
    return peak


def main():
    print(f"Device: {DEVICE}  d_model={D_MODEL}  batch={BATCH_SIZE}  seq_len={SEQ_LEN}  vocab={VOCAB}\n")
    depths = [2, 4, 8, 16, 32, 64]

    print(f"{'n_layers':<10} | {'Baseline (MB)':<15} | {'Optimized (MB)':<15} | {'Baseline x':<12} | {'Optimized x':<12}")
    print("-" * 75)

    base_results = []
    opt_results = []
    for n in depths:
        base_peak = run_baseline(n)
        opt_peak = run_optimized(n)
        base_results.append(base_peak)
        opt_results.append(opt_peak)
        base_x = base_peak / base_results[0]
        opt_x = opt_peak / opt_results[0]
        print(f"{n:<10} | {base_peak:<15.2f} | {opt_peak:<15.2f} | {base_x:<12.2f} | {opt_x:<12.2f}")

    print("\n" + "=" * 75)
    print("ANALYSIS")
    print("=" * 75)
    base_growth = base_results[-1] / base_results[0]
    opt_growth = opt_results[-1] / opt_results[0]
    print(f"Baseline grew {base_growth:.2f}x from {depths[0]} to {depths[-1]} layers ({depths[-1]/depths[0]:.0f}x more layers)")
    print(f"Optimized grew {opt_growth:.2f}x from {depths[0]} to {depths[-1]} layers ({depths[-1]/depths[0]:.0f}x more layers)")
    if opt_growth < base_growth * 0.5:
        print("VRAM growth is substantially flatter with hooks - the headline claim holds, at least partially.")
    else:
        print("VRAM still scales with depth despite the hooks - growth is dominated by something hooks don't address (likely activations).")
    print("=" * 75)


if __name__ == "__main__":
    main()
