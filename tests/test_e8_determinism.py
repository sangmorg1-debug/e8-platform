"""
Determinism verification, scoped honestly, and split into the three
distinct guarantees a planning document (outside this repo) named but
conflated under one "determinism" umbrella:

    DET-001 Binary reproducibility -- identical serialized `.e8c` bytes
            (and therefore identical SHA-256) for identical input.
    DET-002 IR reproducibility -- identical in-memory ConstraintIR (states,
            transitions, masks) for identical input, independent of
            serialization.
    DET-003 Semantic determinism -- identical accept/reject behavior for
            identical input, even across *different* optimizer profiles
            (which are allowed to produce different bytes/IR while
            preserving the language). This is the weakest but broadest
            guarantee: it's the one that must hold even where DET-001/002
            don't (e.g. across profiles, or across compiler versions that
            change optimization strategy).

That earlier document claimed:

    "Deterministic compilation guarantees byte-for-byte SHA-256 identity
    regardless of runtime host environment: identical outputs across
    Windows, Linux, macOS, and varying Python/compiler runtimes."

That was never actually verified anywhere -- there is no multi-OS CI matrix,
and nothing in the test suite even checked `sys.platform`. This session has
one machine (Windows) available, so DET-001 below cannot prove cross-OS
byte-identity. What it *can* verify, and does: the classic single-process
risk factor for accidental Python nondeterminism is PYTHONHASHSEED
randomization (dict iteration order is insertion-order-stable since Python
3.7 regardless of hash seed, but `set` iteration order is not, and this
compiler's implementation touches sets in a few places -- RegexFrontend's
alphabet/epsilon-closure computation, PassManager's reachability sets). This
spawns the compiler in fresh subprocesses under several different
PYTHONHASHSEED values (including OS-randomized) and asserts byte-identical
output -- real evidence for hash-seed independence on this OS, NOT evidence
of cross-platform byte identity.
"""
import json
import os
import subprocess
import sys

import pytest

from e8_core.compiler import Compiler
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.reference import ReferenceRuntime

SCRIPT = os.path.join(os.path.dirname(__file__), "..", "scripts", "compile_corpus_hashes.py")
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ALL_PROFILES = ["speed", "balanced", "deterministic", "tiny", "memory", "debug"]


def _run_with_hashseed(seed) -> list:
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = str(seed)
    env["PYTHONPATH"] = REPO_ROOT + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, SCRIPT], capture_output=True, text=True, env=env, check=True,
    )
    return json.loads(result.stdout)


@pytest.mark.requirement("DET-001")
def test_binary_determinism_hash_seed_independent():
    """DET-001 (best-effort, single-OS): compiling the same corpus under
    profile=deterministic must produce byte-identical artifacts regardless
    of PYTHONHASHSEED. Does not, by itself, prove cross-platform identity."""
    seeds = [0, 1, 42, "random", "random"]
    runs = [_run_with_hashseed(seed) for seed in seeds]

    baseline = runs[0]
    for seed, run in zip(seeds, runs):
        assert run == baseline, f"PYTHONHASHSEED={seed} produced different artifact hashes than baseline"


@pytest.mark.requirement("DET-002")
@pytest.mark.parametrize("pattern", ["abc", "a|b|c", "ab+", "[a-c]*", "(ab|cd)+"])
def test_ir_determinism_deterministic_profile(pattern):
    """DET-002: compiling the same source twice under profile=deterministic
    must produce a structurally identical in-memory ConstraintIR (same
    states/transitions/masks, in the same order) -- a stronger, more direct
    check than comparing serialized bytes, and one that doesn't depend on
    the artifact format at all."""
    ir_a = RegexFrontend().parse(pattern)
    ir_b = RegexFrontend().parse(pattern)

    _, manifest_a = Compiler(profile="deterministic").compile(ir_a, source_type="regex")
    _, manifest_b = Compiler(profile="deterministic").compile(ir_b, source_type="regex")

    assert ir_a.states == ir_b.states
    assert ir_a.transitions == ir_b.transitions
    assert ir_a.masks == ir_b.masks
    assert manifest_a["checksum"] == manifest_b["checksum"]


@pytest.mark.requirement("DET-003")
@pytest.mark.parametrize("pattern", ["abc", "a|b|c", "ab+", "[a-c]*"])
def test_semantic_determinism_across_profiles(pattern):
    """DET-003: every optimizer profile, compiling the same source, must
    accept/reject the exact same language -- even though profiles are free
    to differ at the IR/binary level (DET-001/002 only apply within the
    deterministic profile). Profiles here happen to run identical passes
    today (see docs/compatibility.md), so this also incidentally catches
    any future profile-specific optimization that changes behavior."""
    ir_template = RegexFrontend().parse(pattern)

    # A small oracle corpus: every token this pattern's alphabet uses, plus
    # a couple of out-of-alphabet probes, walked to a few depths.
    alphabet = sorted({tok for m in ir_template.masks for tok in m.allowed_token_ids})
    probes = []
    for depth in range(1, 4):
        for seq in _combinations(alphabet, depth, limit=6):
            probes.append(seq)
    probes.append([])
    probes.append([9999999])  # out-of-alphabet

    results_by_profile = {}
    for profile in ALL_PROFILES:
        ir = RegexFrontend().parse(pattern)
        compiler = Compiler(profile=profile)
        bytecode, _ = compiler.compile(ir, source_type="regex")
        from e8_core.artifact_builder import ArtifactBuilder
        reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
        rt = ReferenceRuntime()
        rt.load(reloaded_ir)
        results_by_profile[profile] = [rt.verify_sequence(seq) for seq in probes]

    baseline_profile = ALL_PROFILES[0]
    baseline = results_by_profile[baseline_profile]
    for profile, results in results_by_profile.items():
        assert results == baseline, (
            f"pattern={pattern!r}: profile {profile!r} disagrees with {baseline_profile!r} "
            f"on probes {probes}: {results} vs {baseline}"
        )


def _combinations(alphabet, depth, limit):
    """Small bounded generator: all `depth`-length tuples over `alphabet`,
    capped at `limit` results to keep the oracle corpus fast."""
    if not alphabet:
        return []
    results = []

    def rec(prefix):
        if len(results) >= limit:
            return
        if len(prefix) == depth:
            results.append(list(prefix))
            return
        for tok in alphabet:
            if len(results) >= limit:
                return
            rec(prefix + [tok])

    rec([])
    return results
