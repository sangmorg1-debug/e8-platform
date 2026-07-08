"""
Real, measured TokenizerBridge precompute cost at Qwen's actual 151k-token
vocabulary scale -- the one number needed to know whether this bridge is
usable for the model actually being targeted, not just the tiny
(1000-token) and GPT-2 (50257-token) scales already measured in
tests/test_e8_tokenizer_bridge.py and e8-bench/results/gpu_mask_benchmark.json.

Deliberately NOT part of the pytest suite: precompute at this vocab size is
too slow to run on every test invocation. Run manually:
    PYTHONPATH=. python scripts/benchmark_qwen_tokenizer_bridge.py
Writes e8-bench/results/qwen_tokenizer_bridge_benchmark.json.
"""
import json
import time
from pathlib import Path

from transformers import AutoTokenizer

from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge

RESULTS_PATH = Path(__file__).resolve().parent.parent / "e8-bench" / "results" / "qwen_tokenizer_bridge_benchmark.json"

MODEL_ID = "Qwen/Qwen1.5-0.5B"


def _measure_precompute(tokenizer, ir, label):
    t0 = time.perf_counter()
    bridge = TokenizerBridge(ir, tokenizer)
    elapsed = time.perf_counter() - t0
    lookup_t0 = time.perf_counter()
    for _ in range(1000):
        bridge.get_allowed_token_ids(bridge.all_state_ids[0])
    lookup_elapsed = (time.perf_counter() - lookup_t0) / 1000
    return {
        "label": label,
        "num_states": len(bridge.all_state_ids),
        "precompute_seconds": elapsed,
        "get_allowed_token_ids_seconds_per_call": lookup_elapsed,
    }


def run():
    load_t0 = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    load_elapsed = time.perf_counter() - load_t0

    results = {
        "tokenizer": MODEL_ID,
        "vocab_size": len(tokenizer),
        "tokenizer_load_seconds": load_elapsed,
        "cases": [],
    }

    # Case 1: same pattern/state-count already measured at 1k and 50k vocab
    # scale, for a direct apples-to-apples comparison.
    ir_small = RegexFrontend().parse("true|false")
    results["cases"].append(_measure_precompute(tokenizer, ir_small, "regex_true_or_false"))

    # Case 2: a slightly larger automaton (more states), to see whether cost
    # scales with state count as the O(states * vocab * token_len) model predicts.
    schema = {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "active": {"type": "boolean"},
        },
        "required": ["name", "active"],
    }
    ir_larger = JSONSchemaFrontend().parse(json.dumps(schema))
    results["cases"].append(_measure_precompute(tokenizer, ir_larger, "json_schema_name_and_active"))

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    run()
