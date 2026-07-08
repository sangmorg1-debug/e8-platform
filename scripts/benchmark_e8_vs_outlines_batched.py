"""
Batched follow-up to scripts/benchmark_e8_vs_outlines.py, which only ran at
batch_size=1 -- exactly where GPU masking loses to CPU (see
scripts/benchmark_batched_gpu_mask.py). This closes that scope limit: does
E8's batched masking design (GPUTokenMaskCache.apply_batch, one gather + one
masked_fill over the whole batch) translate into a real end-to-end
tokens/sec win over Outlines under concurrent generation, not just in the
isolated mask-application microbenchmark?

Outlines' high-level Generator API in the installed version (1.3.1) only
accepts a single string prompt, not a list -- it cannot batch through its
own convenience API. To keep this a fair, apples-to-apples comparison
instead of quietly working around that with N sequential single-prompt
calls, this script uses Outlines' own raw per-backend logits processor
(`outlines.backends.get_regex_logits_processor`, which does implement the
standard `__call__(input_ids, scores)` contract even though it doesn't
subclass `transformers.LogitsProcessor`) directly with a batched
`model.generate()` call -- the same way E8ConstrainedLogitsProcessor is
used. Verified working directly against a batched call before being used
here for timing.

Same real, unquantized Qwen/Qwen1.5-0.5B model as the batch_size=1
benchmark; no Track B vocabulary-quantization work involved.
Run: PYTHONPATH=. python scripts/benchmark_e8_vs_outlines_batched.py
Writes e8-bench/results/e8_vs_outlines_batched_benchmark.json.
"""
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import outlines
import outlines.backends as outlines_backends

from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "e8_vs_outlines_batched_benchmark.json"

MODEL_ID = "Qwen/Qwen1.5-0.5B"
PATTERN = r"\(\d\d\d\) \d\d\d-\d\d\d\d"
PROMPT = "Phone number:"
MAX_NEW_TOKENS = 20
BATCH_SIZES = [1, 4, 16, 32]
REPEATS = 5


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _time_calls(fn, repeats):
    fn()  # warmup: pays one-time JIT/index-construction cost, not timed
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times, outputs = [], []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        outputs.append(out)
    return times, outputs


def run():
    device = _device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float16 if device == "cuda" else torch.float32)
    model.to(device)
    model.eval()

    ir = RegexFrontend().parse(PATTERN)
    outlines_model = outlines.from_transformers(model, tokenizer)

    results = {
        "model": MODEL_ID,
        "device": device,
        "pattern": PATTERN,
        "prompt": PROMPT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repeats": REPEATS,
        "batches": [],
    }

    for batch_size in BATCH_SIZES:
        single_input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
        input_ids = single_input_ids.repeat(batch_size, 1)
        prompt_length = input_ids.shape[1]

        e8_processor = E8ConstrainedLogitsProcessor(
            ir, tokenizer, prompt_length=prompt_length, device=device, model=model
        )
        outlines_core_proc = outlines_backends.get_regex_logits_processor("outlines_core", outlines_model, PATTERN)
        outlines_llg_proc = outlines_backends.get_regex_logits_processor("llguidance", outlines_model, PATTERN)

        def run_e8():
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    logits_processor=[e8_processor],
                    pad_token_id=tokenizer.eos_token_id,
                )
            return [tokenizer.decode(out[r, prompt_length:], skip_special_tokens=True) for r in range(batch_size)]

        def run_outlines_core():
            outlines_core_proc.reset()
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    logits_processor=[outlines_core_proc],
                    pad_token_id=tokenizer.eos_token_id,
                )
            return [tokenizer.decode(out[r, prompt_length:], skip_special_tokens=True) for r in range(batch_size)]

        def run_outlines_llguidance():
            outlines_llg_proc.reset()
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    logits_processor=[outlines_llg_proc],
                    pad_token_id=tokenizer.eos_token_id,
                )
            return [tokenizer.decode(out[r, prompt_length:], skip_special_tokens=True) for r in range(batch_size)]

        def run_baseline():
            with torch.no_grad():
                out = model.generate(
                    input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id,
                )
            return [tokenizer.decode(out[r, prompt_length:], skip_special_tokens=True) for r in range(batch_size)]

        batch_entry = {"batch_size": batch_size, "systems": {}}
        for label, fn in [
            ("e8_platform", run_e8),
            ("outlines_core", run_outlines_core),
            ("outlines_llguidance", run_outlines_llguidance),
            ("unconstrained_baseline", run_baseline),
        ]:
            times, outputs = _time_calls(fn, REPEATS)
            avg_time = sum(times) / len(times)
            total_tokens_per_call = batch_size * MAX_NEW_TOKENS
            last_outputs = outputs[-1]
            matches = [bool(re.fullmatch(PATTERN, o)) for o in last_outputs]
            batch_entry["systems"][label] = {
                "avg_seconds_per_call": avg_time,
                "aggregate_tokens_per_second": total_tokens_per_call / avg_time,
                "all_times_seconds": times,
                "sample_output": last_outputs[0],
                "all_rows_match_pattern": all(matches),
                "num_rows_matching": sum(matches),
                "num_rows_total": len(matches),
            }
            print(batch_size, label, json.dumps(batch_entry["systems"][label], indent=2))

        results["batches"].append(batch_entry)

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
