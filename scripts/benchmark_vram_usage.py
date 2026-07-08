"""
Real, measured GPU memory footprint for E8 platform vs. Outlines (core and
llguidance backends) vs. unconstrained baseline generation -- closing a gap
in the earlier throughput benchmarks (scripts/benchmark_e8_vs_outlines*.py),
which measured tokens/sec but not memory, even though the original (Track B)
claims this project keeps checking itself against leaned heavily on a VRAM
number ("933MB"). Same real, unquantized Qwen/Qwen1.5-0.5B model; no Track B
vocabulary-quantization work involved.

Methodology: one process, one loaded model shared across all four systems
(so the reported numbers are each system's OWN incremental overhead, not
model-loading cost, which is identical for all of them). Before each
system's measurement: run one warmup generate() call (pays one-time
setup/JIT cost), then `torch.cuda.empty_cache()` +
`torch.cuda.reset_peak_memory_stats()`, record the allocated baseline, run
`REPEATS` timed generate() calls, and read back
`torch.cuda.max_memory_allocated()` as that system's peak. The constraint
object itself (E8's GPUTokenMaskCache tensors, Outlines' FSM index) is built
before the reset so its steady-state footprint is captured in the "baseline"
reading, not attributed to a single generate() call's peak; a separate
"constraint object setup" delta is also recorded for transparency.

Run: PYTHONPATH=. python scripts/benchmark_vram_usage.py
Writes e8-bench/results/vram_usage_benchmark.json.
Requires CUDA; exits early with a clear message if unavailable.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import outlines
import outlines.backends as outlines_backends

from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "vram_usage_benchmark.json"

MODEL_ID = "Qwen/Qwen1.5-0.5B"
PATTERN = r"\(\d\d\d\) \d\d\d-\d\d\d\d"
PROMPT = "Phone number:"
MAX_NEW_TOKENS = 20
BATCH_SIZE = 16
REPEATS = 5


def _mb(num_bytes):
    return num_bytes / (1024 * 1024)


def _measure_system(label, setup_fn, generate_fn):
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    before_setup_mb = _mb(torch.cuda.memory_allocated())

    generate_fn()  # warmup, not measured

    torch.cuda.synchronize()
    after_setup_mb = _mb(torch.cuda.memory_allocated())

    torch.cuda.reset_peak_memory_stats()
    for _ in range(REPEATS):
        generate_fn()
    torch.cuda.synchronize()

    peak_during_generation_mb = _mb(torch.cuda.max_memory_allocated())

    return {
        "label": label,
        "allocated_before_setup_mb": before_setup_mb,
        "allocated_after_setup_mb": after_setup_mb,
        "constraint_object_overhead_mb": after_setup_mb - before_setup_mb,
        "peak_allocated_during_generation_mb": peak_during_generation_mb,
    }


def run():
    if not torch.cuda.is_available():
        print("CUDA not available in this environment -- nothing to measure. Exiting.")
        sys.exit(0)

    device = "cuda"
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16)
    model.to(device)
    model.eval()
    torch.cuda.synchronize()
    model_only_mb = _mb(torch.cuda.memory_allocated())

    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device).repeat(BATCH_SIZE, 1)

    ir = RegexFrontend().parse(PATTERN)
    outlines_model = outlines.from_transformers(model, tokenizer)

    results = {
        "model": MODEL_ID,
        "batch_size": BATCH_SIZE,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repeats": REPEATS,
        "cuda_device_name": torch.cuda.get_device_name(0),
        "model_only_allocated_mb": model_only_mb,
        "systems": {},
    }

    def make_generate_fn(logits_processor):
        def _fn():
            with torch.no_grad():
                model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    logits_processor=logits_processor,
                    pad_token_id=tokenizer.eos_token_id,
                )
        return _fn

    # --- E8 platform ---
    e8_processor = E8ConstrainedLogitsProcessor(
        ir, tokenizer, prompt_length=input_ids.shape[1], device=device, model=model
    )
    entry = _measure_system("e8_platform", None, make_generate_fn([e8_processor]))
    results["systems"]["e8_platform"] = entry
    print(json.dumps(entry, indent=2))
    del e8_processor

    # --- Outlines (outlines_core backend) ---
    outlines_core_proc = outlines_backends.get_regex_logits_processor("outlines_core", outlines_model, PATTERN)

    def gen_core():
        outlines_core_proc.reset()
        with torch.no_grad():
            model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                logits_processor=[outlines_core_proc],
                pad_token_id=tokenizer.eos_token_id,
            )

    entry = _measure_system("outlines_core", None, gen_core)
    results["systems"]["outlines_core"] = entry
    print(json.dumps(entry, indent=2))
    del outlines_core_proc

    # --- Outlines (llguidance backend) ---
    outlines_llg_proc = outlines_backends.get_regex_logits_processor("llguidance", outlines_model, PATTERN)

    def gen_llg():
        outlines_llg_proc.reset()
        with torch.no_grad():
            model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                logits_processor=[outlines_llg_proc],
                pad_token_id=tokenizer.eos_token_id,
            )

    entry = _measure_system("outlines_llguidance", None, gen_llg)
    results["systems"]["outlines_llguidance"] = entry
    print(json.dumps(entry, indent=2))
    del outlines_llg_proc

    # --- Unconstrained baseline ---
    entry = _measure_system("unconstrained_baseline", None, make_generate_fn(None))
    results["systems"]["unconstrained_baseline"] = entry
    print(json.dumps(entry, indent=2))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
