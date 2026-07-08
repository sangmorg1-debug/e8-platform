"""
Real, measured latency comparison: pure-Python mask application
(ExecutionBackend-style list scan) vs GPUTokenMaskCache tensor masking,
on CPU and on CUDA if available. Writes results to
e8-bench/results/gpu_mask_benchmark.json -- no hardcoded/estimated numbers.
"""
import json
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer

from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_runtime.gpu_backend import GPUTokenMaskCache

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "gpu_mask_benchmark.json"


def _time_python_mask_application(bridge, state, vocab_size, iterations):
    allowed = set(bridge.get_allowed_token_ids(state))
    logits = [0.0] * vocab_size
    start = time.perf_counter()
    for _ in range(iterations):
        masked = [logits[i] if i in allowed else float("-inf") for i in range(vocab_size)]
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def _time_tensor_mask_application(cache, state, vocab_size, device, iterations):
    logits = torch.randn(vocab_size, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(iterations):
        masked = cache.apply(logits, state)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return elapsed / iterations


def run():
    tokenizer = AutoTokenizer.from_pretrained("gpt2")
    ir = RegexFrontend().parse("true|false")

    precompute_start = time.perf_counter()
    bridge = TokenizerBridge(ir, tokenizer)
    precompute_elapsed = time.perf_counter() - precompute_start

    state = bridge.all_state_ids[0]
    vocab_size = bridge.vocab_size

    results = {
        "tokenizer": "gpt2",
        "vocab_size": vocab_size,
        "num_states": len(bridge.all_state_ids),
        "precompute_seconds": precompute_elapsed,
        "iterations_per_measurement": 200,
    }

    cpu_cache = GPUTokenMaskCache(bridge, device="cpu")
    results["python_list_scan_seconds_per_call"] = _time_python_mask_application(
        bridge, state, vocab_size, iterations=200
    )
    results["cpu_tensor_mask_seconds_per_call"] = _time_tensor_mask_application(
        cpu_cache, state, vocab_size, "cpu", iterations=200
    )

    if torch.cuda.is_available():
        cuda_cache = GPUTokenMaskCache(bridge, device="cuda")
        results["cuda_device_name"] = torch.cuda.get_device_name(0)
        results["cuda_tensor_mask_seconds_per_call"] = _time_tensor_mask_application(
            cuda_cache, state, vocab_size, "cuda", iterations=200
        )
    else:
        results["cuda_tensor_mask_seconds_per_call"] = None
        results["cuda_device_name"] = None

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
