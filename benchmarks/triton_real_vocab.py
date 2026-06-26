"""
Phase 4 of ROADMAP.md: re-tune and re-measure the Triton fused-CE kernel at
Qwen3's real vocabulary size (151,936), not the toy 5,000-word vocab used
when the kernel was first fixed (see triton_kernels.py history). Starting
point for tuning comes from Liger Kernel's actual source constants
(captured in ROADMAP.md's Phase 4 section):

    BLOCK_SIZE_V = min(next_power_of_2(V), 64 * 1024)

vs our current BLOCK_SIZE_V=128 (tuned for V=5000 toy scale, never
revisited for real vocab size).
"""
import time
import torch
from neuro_symbolic.triton_kernels import FusedLinearCrossEntropyTriton
from neuro_symbolic.kernels import FusedLinearCrossEntropyFunction

DEVICE = torch.device("cuda")
N, D, V = 256, 1024, 151936  # real Qwen3-0.6B hidden_size and vocab_size


def bench(fn, *args, iters=5):
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iters):
        loss = fn(*args)
        loss.backward()
        for a in args:
            if isinstance(a, torch.Tensor) and a.grad is not None:
                a.grad = None
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / iters * 1000  # ms/iter


def main():
    torch.manual_seed(0)
    x = torch.randn(N, D, device=DEVICE, requires_grad=True)
    weight = torch.randn(V, D, device=DEVICE, requires_grad=True) * 0.02
    targets = torch.randint(0, V, (N,), device=DEVICE)

    print(f"N={N}  D={D}  V={V} (real Qwen3-0.6B vocab)\n")

    print("Correctness check (Triton vs PyTorch fallback)...")
    x1 = x.clone().detach().requires_grad_(True)
    w1 = weight.clone().detach().requires_grad_(True)
    x2 = x.clone().detach().requires_grad_(True)
    w2 = weight.clone().detach().requires_grad_(True)

    loss_triton = FusedLinearCrossEntropyTriton.apply(x1, w1, targets, None)
    loss_triton.backward()
    loss_fallback = FusedLinearCrossEntropyFunction.apply(x2, w2, targets, None, 1024)
    loss_fallback.backward()

    print(f"  loss diff: {(loss_triton - loss_fallback).abs().item():.6f}")
    print(f"  grad_x max diff: {(x1.grad - x2.grad).abs().max().item():.6f}")
    print(f"  grad_w max diff: {(w1.grad - w2.grad).abs().max().item():.6f}")

    print("\nThroughput at real vocab size...")
    triton_ms = bench(
        lambda xx, ww: FusedLinearCrossEntropyTriton.apply(xx, ww, targets, None),
        x.clone().detach().requires_grad_(True), weight.clone().detach().requires_grad_(True),
    )
    fallback_ms = bench(
        lambda xx, ww: FusedLinearCrossEntropyFunction.apply(xx, ww, targets, None, 1024),
        x.clone().detach().requires_grad_(True), weight.clone().detach().requires_grad_(True),
    )
    print(f"  Triton:           {triton_ms:.2f} ms/iter")
    print(f"  PyTorch fallback: {fallback_ms:.2f} ms/iter")
    print(f"  Ratio (Triton/fallback): {triton_ms / fallback_ms:.2f}x")

    gate_pass = triton_ms < fallback_ms * 2.0
    print(f"\nGate (Triton must not regress >2x vs fallback): {'PASS' if gate_pass else 'FAIL'}")


if __name__ == "__main__":
    main()
