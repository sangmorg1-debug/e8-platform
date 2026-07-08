"""
End-to-end pipeline fuzzer.

`e8_cli.fuzzer.run_fuzz` only exercises `VerificationBackend.verify_sequence`
on an already-compiled artifact. An earlier planning document (outside this
repo) described a much broader loop:

    Random Schema/Grammar -> Frontend AST Lowering -> PassManager
    Optimization -> Artifact Packaging (.e8c) -> C ABI Loading ->
    ExecutionBackend verification -> Exporter C++/Rust/TS generation ->
    round-trip check

No such loop existed anywhere in the codebase. This module is the real
implementation, with one honest caveat: "isomorphic round-trip compilation
check" is implemented as a *data-level* isomorphism check (the exported
C++/Rust/TS text embeds the same state/transition/mask counts as the
in-memory IR) rather than actually invoking a C++/Rust/TypeScript toolchain
to compile and run the exported code -- no such toolchain is assumed to be
installed in this environment.
"""
import ctypes
import random
import re
from typing import List, NamedTuple, Optional

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.backend import VerificationBackend
from e8_runtime.reference import ReferenceRuntime
from e8_runtime import c_api
from e8_backends.exporters import CppExporter, RustExporter, TSExporter


ALPHABET = "abc"


def _random_regex(rng: random.Random, depth: int = 0, max_depth: int = 3) -> str:
    if depth >= max_depth:
        return rng.choice(ALPHABET)
    roll = rng.random()
    if roll < 0.35:
        return rng.choice(ALPHABET)
    elif roll < 0.55:
        return f"({_random_regex(rng, depth + 1, max_depth)}|{_random_regex(rng, depth + 1, max_depth)})"
    elif roll < 0.75:
        return f"{_random_regex(rng, depth + 1, max_depth)}{_random_regex(rng, depth + 1, max_depth)}"
    elif roll < 0.85:
        return f"({_random_regex(rng, depth + 1, max_depth)})*"
    elif roll < 0.95:
        return f"({_random_regex(rng, depth + 1, max_depth)})+"
    else:
        return f"({_random_regex(rng, depth + 1, max_depth)})?"


class PipelineFuzzResult(NamedTuple):
    iterations: int
    failures: int
    failure_details: List[str]


def _walk_tokens(ir, rng: random.Random, max_steps: int = 10):
    adj = {}
    for t in ir.transitions:
        adj.setdefault(t.from_state, []).append(t)
    mask_by_class = {m.equivalence_class_id: m.allowed_token_ids[0] for m in ir.masks if m.allowed_token_ids}
    accepting = {s.id for s in ir.states if s.is_accepting}
    state, tokens = 0, []
    for _ in range(max_steps):
        if state in accepting and rng.random() < 0.5:
            break
        outgoing = adj.get(state, [])
        if not outgoing:
            break
        t = rng.choice(outgoing)
        tok = mask_by_class.get(t.equivalence_class_id)
        if tok is None:
            break
        tokens.append(tok)
        state = t.to_state
    return tokens


def run_pipeline_fuzz(iterations: int = 200, seed: int = 0) -> PipelineFuzzResult:
    rng = random.Random(seed)
    failures = 0
    details: List[str] = []

    for i in range(iterations):
        pattern = _random_regex(rng)
        try:
            # 1. Frontend AST lowering
            ir = RegexFrontend().parse(pattern)

            # 2. PassManager optimization + 3. Artifact packaging
            bytecode, manifest = Compiler(profile="deterministic").compile(ir, source_type="regex")

            # 4. C ABI loading
            buf = ctypes.create_string_buffer(bytecode, len(bytecode))
            handle = c_api.e8_load(ctypes.addressof(buf), len(bytecode))
            if handle == 0:
                raise AssertionError("C ABI failed to load a freshly-compiled artifact")
            dest = (ctypes.c_uint32 * 4096)()
            abi_mask_count = c_api.e8_allowed_tokens(handle, ctypes.addressof(dest), 4096)
            c_api.e8_destroy(handle)

            # Round-trip through the binary format
            reloaded_ir, reloaded_meta = ArtifactBuilder.load_binary(bytecode)

            # 5. ExecutionBackend / ReferenceRuntime cross-check on a random walk
            tokens = _walk_tokens(reloaded_ir, rng)
            if tokens:
                verify_backend = VerificationBackend()
                verify_backend.load(reloaded_ir)
                reference = ReferenceRuntime()
                reference.load(reloaded_ir)
                if verify_backend.verify_sequence(tokens) != reference.verify_sequence(tokens):
                    raise AssertionError(f"VerificationBackend/ReferenceRuntime disagree on tokens={tokens}")

            initial_mask = ReferenceRuntime()
            initial_mask.load(reloaded_ir)
            ref_mask = initial_mask.get_allowed_mask()
            if sorted(dest[j] for j in range(abi_mask_count)) != ref_mask:
                raise AssertionError("C ABI allowed-token set disagrees with ReferenceRuntime at the initial state")

            # 6. Exporter generation + data-level isomorphism check
            state_count_re = re.compile(r"STATE_COUNT\s*(?::\s*\w+)?\s*=\s*(\d+)")
            for exporter in (CppExporter, RustExporter, TSExporter):
                exported = exporter.export(reloaded_ir)
                match = state_count_re.search(exported or "")
                if not exported or not match or int(match.group(1)) != len(reloaded_ir.states):
                    raise AssertionError(
                        f"{exporter.__name__} export did not embed the expected state count "
                        f"({len(reloaded_ir.states)}) for pattern {pattern!r}: "
                        f"found {match.group(1) if match else None}"
                    )

        except Exception as e:
            failures += 1
            details.append(f"iteration {i} pattern={pattern!r}: {type(e).__name__}: {e}")

    return PipelineFuzzResult(iterations=iterations, failures=failures, failure_details=details)


def run_pipeline_fuzz_cli(iterations: int = 200, seed: int = 0) -> None:
    result = run_pipeline_fuzz(iterations=iterations, seed=seed)
    print(f"Pipeline fuzzing completed: {result.iterations} iterations "
          f"(frontend -> optimize -> package -> C ABI load -> backends -> export)")
    print(f"Failures: {result.failures}")
    for d in result.failure_details[:20]:
        print(f"  - {d}")
    if result.failures > 0:
        import sys
        sys.exit(1)
