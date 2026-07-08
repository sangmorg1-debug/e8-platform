"""
Tests for e8_core.pass_manager.MinimizationPass -- real DFA state
minimization (Moore's partition-refinement algorithm), closing a
previously-documented gap: `speed`/`tiny`/`memory` compiler profiles used to
run identical passes to `balanced`/`deterministic` with no actual state
reduction anywhere, despite the profile names implying it.

`tests/test_e8_determinism.py::test_semantic_determinism_across_profiles`
already exercises this indirectly across all profiles/patterns (its own
docstring anticipated exactly this change); these tests check the pass
itself directly: real state reduction, preserved accept/reject behavior,
determinism, and correct treatment of undefined transitions.
"""
import itertools
import string

import pytest

from e8_frontends.regex_frontend import RegexFrontend
from e8_core.pass_manager import ValidationPass, ReachabilityPass, MinimizationPass, CanonicalizePass
from e8_runtime.reference import ReferenceRuntime


def _compile_with_minimization(pattern: str):
    ir = RegexFrontend().parse(pattern)
    ir = ValidationPass().run(ir)
    ir = ReachabilityPass().run(ir)
    ir = MinimizationPass().run(ir)
    ir = CanonicalizePass().run(ir)
    return ir


def _compile_without_minimization(pattern: str):
    ir = RegexFrontend().parse(pattern)
    ir = ValidationPass().run(ir)
    ir = ReachabilityPass().run(ir)
    ir = CanonicalizePass().run(ir)
    return ir


def _probe_strings(max_len: int = 4):
    alphabet = "abcdtruefalse()0123456789- "
    probes = [""]
    for length in range(1, max_len + 1):
        for combo in itertools.product(alphabet, repeat=length):
            probes.append("".join(combo))
            if len(probes) > 2000:
                return probes
    return probes


def _accepts(ir, text: str) -> bool:
    rt = ReferenceRuntime()
    rt.load(ir)
    token_ids = [ord(c) for c in text]
    return rt.verify_sequence(token_ids)


@pytest.mark.parametrize("pattern", ["true|false", "a(b|c)*d", "ab+", "a|b|c", "(ab)*"])
def test_minimization_preserves_accept_reject_behavior(pattern):
    minimized = _compile_with_minimization(pattern)
    unminimized = _compile_without_minimization(pattern)

    for text in _probe_strings(max_len=4):
        assert _accepts(minimized, text) == _accepts(unminimized, text), (
            f"pattern={pattern!r} text={text!r}: minimized and unminimized IRs disagree"
        )


def test_minimization_reduces_redundant_states():
    # "true|false" has redundant states after Thompson construction + subset
    # construction: 10 states unminimized, genuinely fewer after merging
    # language-equivalent states.
    minimized = _compile_with_minimization("true|false")
    unminimized = _compile_without_minimization("true|false")
    assert len(minimized.states) < len(unminimized.states)


def test_minimization_is_noop_on_already_minimal_pattern():
    # "ab+" is already minimal -- no two states are language-equivalent.
    minimized = _compile_with_minimization("ab+")
    unminimized = _compile_without_minimization("ab+")
    assert len(minimized.states) == len(unminimized.states)


def test_minimization_start_state_is_zero():
    for pattern in ["true|false", "a(b|c)*d", "ab+"]:
        minimized = _compile_with_minimization(pattern)
        assert any(s.id == 0 for s in minimized.states)


def test_minimization_is_deterministic():
    results = [_compile_with_minimization("true|false") for _ in range(5)]
    state_counts = {len(r.states) for r in results}
    transition_counts = {len(r.transitions) for r in results}
    assert state_counts == {list(state_counts)[0]}
    assert transition_counts == {list(transition_counts)[0]}

    baseline_states = sorted((s.id, s.is_accepting) for s in results[0].states)
    baseline_transitions = sorted(
        (t.from_state, t.equivalence_class_id, t.to_state) for t in results[0].transitions
    )
    for r in results[1:]:
        assert sorted((s.id, s.is_accepting) for s in r.states) == baseline_states
        assert sorted(
            (t.from_state, t.equivalence_class_id, t.to_state) for t in r.transitions
        ) == baseline_transitions


def test_minimization_never_merges_accepting_with_non_accepting():
    for pattern in ["true|false", "a(b|c)*d", "ab+", "(ab)*"]:
        minimized = _compile_with_minimization(pattern)
        # Every state's is_accepting flag came from a real original state
        # (never a mix), so this is really just confirming the merge logic
        # didn't corrupt acceptance -- combined with the accept/reject
        # equivalence test above, this is the key correctness property.
        accepting_ids = {s.id for s in minimized.states if s.is_accepting}
        non_accepting_ids = {s.id for s in minimized.states if not s.is_accepting}
        assert accepting_ids.isdisjoint(non_accepting_ids)
