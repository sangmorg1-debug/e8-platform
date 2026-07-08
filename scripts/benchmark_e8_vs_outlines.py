"""
Track-A-only competitive benchmark: this platform's constrained decoding
(E8ConstrainedLogitsProcessor) vs. Outlines (outlines_core backend, Rust
FSM) vs. Outlines-with-llguidance (llguidance backend) vs. unconstrained
baseline generation -- all against the SAME real, unquantized model
(Qwen/Qwen1.5-0.5B). No vocabulary-quantization/lattice-compression
technique (that's Track B, a separate research direction living in
`neuro_symbolic`) is involved anywhere in this script; this isolates
whether this platform's own schema-constraint mechanism is competitive,
deliberately not conflated with Track B's model-compression claims.

Correctness (not just speed) is checked: every constrained system's output
must match the target regex exactly; the unconstrained baseline is recorded
for reference and is expected to almost never match a rigid format like this
-- that is the point of constrained decoding, not a bug in the baseline.

Run: PYTHONPATH=. python scripts/benchmark_e8_vs_outlines.py
Writes e8-bench/results/e8_vs_outlines_benchmark.json.
"""
import json
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import outlines

from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "e8_vs_outlines_benchmark.json"

MODEL_ID = "Qwen/Qwen1.5-0.5B"
PATTERN = r"\(\d\d\d\) \d\d\d-\d\d\d\d"
PROMPT = "Phone number:"
MAX_NEW_TOKENS = 20
REPEATS = 5


def _device():
    return "cuda" if torch.cuda.is_available() else "cpu"


def _time_calls(fn, repeats):
    # one warmup call to pay one-time JIT/index-construction cost, not
    # counted in the timed measurements
    fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    times = []
    outputs = []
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
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    model.to(device)
    model.eval()

    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
    prompt_length = input_ids.shape[1]

    results = {
        "model": MODEL_ID,
        "device": device,
        "pattern": PATTERN,
        "prompt": PROMPT,
        "max_new_tokens": MAX_NEW_TOKENS,
        "repeats": REPEATS,
        "systems": {},
    }

    setup_seconds = {}

    # --- E8 platform ---
    ir = RegexFrontend().parse(PATTERN)
    t0 = time.perf_counter()
    e8_processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, device=device, model=model)
    setup_seconds["e8_platform"] = time.perf_counter() - t0

    def run_e8():
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                logits_processor=[e8_processor],
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0, prompt_length:], skip_special_tokens=True)
        return text

    # --- Outlines (outlines_core backend) ---
    outlines_model = outlines.from_transformers(model, tokenizer)
    t0 = time.perf_counter()
    gen_core = outlines.Generator(outlines_model, outlines.regex(PATTERN))
    setup_seconds["outlines_core"] = time.perf_counter() - t0

    def run_outlines_core():
        return gen_core(PROMPT, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    # --- Outlines (llguidance backend) ---
    t0 = time.perf_counter()
    gen_llg = outlines.Generator(outlines_model, outlines.regex(PATTERN), backend="llguidance")
    setup_seconds["outlines_llguidance"] = time.perf_counter() - t0

    def run_outlines_llguidance():
        return gen_llg(PROMPT, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)

    setup_seconds["unconstrained_baseline"] = 0.0

    # --- Unconstrained baseline ---
    def run_baseline():
        with torch.no_grad():
            out = model.generate(
                input_ids,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(out[0, prompt_length:], skip_special_tokens=True)
        return text

    for label, fn in [
        ("e8_platform", run_e8),
        ("outlines_core", run_outlines_core),
        ("outlines_llguidance", run_outlines_llguidance),
        ("unconstrained_baseline", run_baseline),
    ]:
        times, outputs = _time_calls(fn, REPEATS)
        matches = [bool(re.fullmatch(PATTERN, o)) for o in outputs]
        avg_time = sum(times) / len(times)
        results["systems"][label] = {
            "setup_seconds": setup_seconds[label],
            "avg_seconds_per_call": avg_time,
            "tokens_per_second": MAX_NEW_TOKENS / avg_time,
            "all_times_seconds": times,
            "sample_output": outputs[0],
            "all_outputs_match_pattern": all(matches),
            "match_flags": matches,
        }
        print(label, json.dumps(results["systems"][label], indent=2))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
