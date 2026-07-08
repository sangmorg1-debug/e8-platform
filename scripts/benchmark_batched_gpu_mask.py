"""
Real, measured latency for BATCHED mask application (GPUTokenMaskCache.
apply_batch) at increasing batch sizes, on CPU and CUDA -- the direct
follow-up to scripts/benchmark_gpu_mask.py, which found that a single
unbatched CUDA mask application was *slower* than the CPU tensor path
because kernel-launch/synchronize overhead dominates at batch_size=1.

This answers: at what batch size (if any) does CUDA batched masking
actually beat CPU, for a real vocab size (GPT-2, 50257 tokens)? No number
here is assumed -- all measured on this machine (GTX 1660 Ti).
Run: PYTHONPATH=. python scripts/benchmark_batched_gpu_mask.py
Writes e8-bench/results/batched_gpu_mask_benchmark.json.
"""
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_runtime.gpu_backend import GPUTokenMaskCache

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "batched_gpu_mask_benchmark.json"

BATCH_SIZES = [1, 4, 16, 64, 256]
ITERATIONS = 100


def _time_batched(cache, state, vocab_size, device, batch_size, iterations):
    states = [state] * batch_size
    logits = torch.randn(batch_size, vocab_size, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        masked = cache.apply_batch(logits, states)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def _time_python_loop_per_row(bridge, state, vocab_size, batch_size, iterations):
    allowed = set(bridge.get_allowed_token_ids(state))
    logits = [[0.0] * vocab_size for _ in range(batch_size)]
    start = time.perf_counter()
    for _ in range(iterations):
        masked = [
            [logits[r][i] if i in allowed else float("-inf") for i in range(vocab_size)]
            for r in range(batch_size)
        ]
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def run():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    ir = RegexFrontend().parse("true|false")
    bridge = TokenizerBridge(ir, tokenizer)
    state = bridge.all_state_ids[0]
    vocab_size = bridge.vocab_size

    cpu_cache = GPUTokenMaskCache(bridge, device="cpu")
    cuda_cache = GPUTokenMaskCache(bridge, device="cuda") if torch.cuda.is_available() else None

    results = {
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "iterations_per_measurement": ITERATIONS,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "batches": [],
    }

    for batch_size in BATCH_SIZES:
        entry = {"batch_size": batch_size}
        entry["cpu_tensor_batched_seconds_per_call"] = _time_batched(
            cpu_cache, state, vocab_size, "cpu", batch_size, ITERATIONS
        )
        if cuda_cache is not None:
            entry["cuda_tensor_batched_seconds_per_call"] = _time_batched(
                cuda_cache, state, vocab_size, "cuda", batch_size, ITERATIONS
            )
        else:
            entry["cuda_tensor_batched_seconds_per_call"] = None
        # Python-loop baseline only for small batches -- it's O(batch*vocab)
        # per call and gets very slow; cap to keep this script's runtime sane.
        if batch_size <= 16:
            entry["python_nested_loop_seconds_per_call"] = _time_python_loop_per_row(
                bridge, state, vocab_size, batch_size, iterations=20
            )
        else:
            entry["python_nested_loop_seconds_per_call"] = None
        results["batches"].append(entry)
        print(json.dumps(entry, indent=2))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
