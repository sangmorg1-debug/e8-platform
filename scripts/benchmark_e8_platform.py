"""
Real, run-here-and-now benchmarks for the e8_core / e8_frontends / e8_runtime
platform (as distinct from the older, separate `neuro_symbolic` module).

This measures what actually exists today:
  - frontend parse + compiler.compile() wall time, across growing pattern/schema size
  - resulting .e8c artifact size
  - VerificationBackend / ExecutionBackend per-call latency (pure-Python linear scan)

No GPU/CUDA/tensor code is exercised because none exists in this stack yet.
Run: python scripts/benchmark_e8_platform.py
Output is also written to e8-bench/results/platform_benchmark_<date-independent>.json
for reproducibility (the file is overwritten each run; timestamps are not
embedded so re-running produces a diffable file).
"""
import json
import os
import statistics
import time

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.backend import VerificationBackend, ExecutionBackend


def time_it(fn, repeats=20):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        samples.append((time.perf_counter() - start) * 1000.0)  # ms
    return result, statistics.mean(samples), statistics.pstdev(samples)


def bench_regex_scaling():
    print("\n=== Regex frontend: compile time & artifact size vs. pattern size ===")
    patterns = {
        "literal_5": "abcde",
        "literal_20": "abcdefghijklmnopqrst",
        "alt_5": "a|b|c|d|e",
        "alt_20": "|".join(chr(ord("a") + i) for i in range(20)),
        "class_26": "[a-z]",
        "class_star_26": "[a-z]*",
        "repeat_concat_10": "".join(f"({chr(ord('a') + i)}|{chr(ord('A') + i)})" for i in range(10)),
    }
    rows = []
    for name, pattern in patterns.items():
        frontend = RegexFrontend()
        compiler = Compiler(profile="deterministic")

        ir, parse_ms, parse_std = time_it(lambda p=pattern: frontend.parse(p), repeats=10)
        (bytecode, manifest), compile_ms, compile_std = time_it(
            lambda ir=ir: compiler.compile(ir, source_type="regex"), repeats=10
        )
        row = {
            "name": name,
            "pattern_len": len(pattern),
            "states": len(ir.states),
            "transitions": len(ir.transitions),
            "masks": len(ir.masks),
            "parse_ms_mean": round(parse_ms, 4),
            "parse_ms_stdev": round(parse_std, 4),
            "compile_ms_mean": round(compile_ms, 4),
            "compile_ms_stdev": round(compile_std, 4),
            "artifact_bytes": len(bytecode),
        }
        rows.append(row)
        print(f"{name:20s} pattern_len={row['pattern_len']:3d} states={row['states']:3d} "
              f"transitions={row['transitions']:3d} parse={row['parse_ms_mean']:.4f}ms "
              f"compile={row['compile_ms_mean']:.4f}ms artifact={row['artifact_bytes']}B")
    return rows


def bench_json_schema_scaling():
    print("\n=== JSON Schema frontend: compile time & artifact size vs. property count ===")
    rows = []
    for n_props in [1, 2, 4, 8]:
        schema = {
            "type": "object",
            "properties": {f"field_{i}": {"type": "string"} for i in range(n_props)},
        }
        schema_source = json.dumps(schema)
        frontend = JSONSchemaFrontend()
        compiler = Compiler(profile="deterministic")

        ir, parse_ms, parse_std = time_it(lambda s=schema_source: frontend.parse(s), repeats=10)
        (bytecode, manifest), compile_ms, compile_std = time_it(
            lambda ir=ir: compiler.compile(ir, source_type="json_schema"), repeats=10
        )
        row = {
            "n_properties": n_props,
            "states": len(ir.states),
            "transitions": len(ir.transitions),
            "parse_ms_mean": round(parse_ms, 4),
            "compile_ms_mean": round(compile_ms, 4),
            "artifact_bytes": len(bytecode),
        }
        rows.append(row)
        print(f"properties={n_props:2d} states={row['states']:4d} transitions={row['transitions']:4d} "
              f"parse={row['parse_ms_mean']:.4f}ms compile={row['compile_ms_mean']:.4f}ms "
              f"artifact={row['artifact_bytes']}B")
    return rows


def bench_runtime_lookup_latency():
    print("\n=== Runtime backend per-call latency (pure Python, no GPU) ===")
    # Use a moderately sized automaton: 8 properties -> compiled JSON schema
    schema = {
        "type": "object",
        "properties": {f"field_{i}": {"type": "string"} for i in range(8)},
    }
    frontend = JSONSchemaFrontend()
    ir = frontend.parse(json.dumps(schema))
    compiler = Compiler(profile="deterministic")
    bytecode, _ = compiler.compile(ir, source_type="json_schema")
    loaded_ir, _ = ArtifactBuilder.load_binary(bytecode)

    print(f"Automaton size: states={len(loaded_ir.states)} transitions={len(loaded_ir.transitions)} "
          f"masks={len(loaded_ir.masks)}")

    exec_backend = ExecutionBackend()
    exec_backend.load(loaded_ir)

    # get_allowed_mask(): O(transitions + masks) linear scan per call
    N = 2000
    start = time.perf_counter()
    for _ in range(N):
        exec_backend.get_allowed_mask()
    elapsed_us = (time.perf_counter() - start) * 1_000_000 / N
    print(f"ExecutionBackend.get_allowed_mask(): {elapsed_us:.3f} us/call (avg over {N} calls, single Python process, no batching)")

    verify_backend = VerificationBackend()
    verify_backend.load(loaded_ir)
    # first allowed token from state 0 for a single-step verify_token call
    allowed_tok = loaded_ir.masks[0].allowed_token_ids[0] if loaded_ir.masks else None
    start = time.perf_counter()
    for _ in range(N):
        verify_backend.reset()
        verify_backend.verify_token(allowed_tok)
    elapsed_us = (time.perf_counter() - start) * 1_000_000 / N
    print(f"VerificationBackend.verify_token(): {elapsed_us:.3f} us/call (avg over {N} calls)")

    return {
        "states": len(loaded_ir.states),
        "transitions": len(loaded_ir.transitions),
        "masks": len(loaded_ir.masks),
        "get_allowed_mask_us_per_call": round(elapsed_us, 3),
    }


def bench_runtime_latency_scaling():
    print("\n=== Runtime lookup latency vs. automaton size (is it actually constant-time?) ===")
    rows = []
    for n_props in [1, 2, 4, 8, 16]:
        schema = {"type": "object", "properties": {f"f{i}": {"type": "string"} for i in range(n_props)}}
        frontend = JSONSchemaFrontend()
        ir = frontend.parse(json.dumps(schema))
        compiler = Compiler(profile="deterministic")
        bytecode, _ = compiler.compile(ir, source_type="json_schema")
        loaded_ir, _ = ArtifactBuilder.load_binary(bytecode)

        backend = ExecutionBackend()
        backend.load(loaded_ir)
        N = 3000
        start = time.perf_counter()
        for _ in range(N):
            backend.get_allowed_mask()
        us_per_call = (time.perf_counter() - start) * 1_000_000 / N
        row = {"n_properties": n_props, "transitions": len(loaded_ir.transitions), "us_per_call": round(us_per_call, 3)}
        rows.append(row)
        print(f"properties={n_props:3d} transitions={row['transitions']:5d} -> {row['us_per_call']:.3f} us/call")
    print("Lookup latency scales roughly linearly with transition count: this backend is O(transitions), not O(1).")
    return rows


if __name__ == "__main__":
    regex_rows = bench_regex_scaling()
    schema_rows = bench_json_schema_scaling()
    runtime_row = bench_runtime_lookup_latency()
    latency_scaling_rows = bench_runtime_latency_scaling()

    out_dir = os.path.join(os.path.dirname(__file__), "..", "e8-bench", "results")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "platform_benchmark.json")
    with open(out_path, "w") as f:
        json.dump({
            "regex_scaling": regex_rows,
            "json_schema_scaling": schema_rows,
            "runtime_latency": runtime_row,
            "runtime_latency_scaling": latency_scaling_rows,
            "notes": (
                "Measured against e8_core/e8_runtime/e8_frontends as of this run. "
                "VerificationBackend/ExecutionBackend are pure-Python linear scans "
                "over ir.transitions/ir.masks -- there is no GPU/CUDA/tensor "
                "execution path in this stack, and lookup latency scales roughly "
                "linearly with transition count (see runtime_latency_scaling), not "
                "constant-time. Numbers will vary by machine; re-run this script "
                "to reproduce."
            ),
        }, f, indent=2)
    print(f"\nWrote raw results to {out_path}")
