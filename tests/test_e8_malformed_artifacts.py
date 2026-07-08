"""
Structurally-valid-but-malformed artifact corpus.

An earlier planning document (outside this repo) named a set of "threats" to
validate beyond simple truncation/checksum corruption (already covered by
tests/test_e8_regressions.py and the ad hoc corruption testing referenced in
docs/THREAT_MODEL.md): invalid state IDs, duplicate start states, impossible
transition indices, unreachable accept states, unsupported version fields,
malformed metadata blocks. This file is the actual corpus, built during the
Phase III.5 continuation of the compiler-platform audit.

Every case here must fail *cleanly* -- a typed E8 error, never a raw
builtin exception (IndexError/struct.error/KeyError/...), never a crash,
never silent wrong behavior.
"""
import json
import struct

import pytest

from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.artifact_builder import ArtifactBuilder, ARTIFACT_LAYOUT_VERSION
from e8_core.compiler import Compiler
from e8_core.errors import ValidationError, ArtifactError, E8Error


def _minimal_metadata(**overrides):
    meta = {
        "compiler_version": "0.1.0",
        "optimizer_profile": "balanced",
        "optimization_passes": [],
        "source_grammar_type": "test",
        "capabilities": {"generation": "full", "verification": "full", "streaming": "full", "batching": "partial"},
        "build_fingerprint": "test",
        "determinism": {"bytecode_stable": True, "execution_deterministic": True},
    }
    meta.update(overrides)
    return meta


# ---------------------------------------------------------------------------
# 1. Invalid state IDs referenced by transitions
# ---------------------------------------------------------------------------

def test_transition_references_nonexistent_state_is_rejected():
    ir = ConstraintIR(
        states=[State(0, True)],
        transitions=[Transition(from_state=0, equivalence_class_id=0, to_state=42)],  # state 42 doesn't exist
        masks=[MaskDescriptor(0, [1])],
    )
    with pytest.raises(ValidationError):
        Compiler(profile="deterministic").compile(ir, source_type="test")


# ---------------------------------------------------------------------------
# 2. Duplicate / missing start states
# ---------------------------------------------------------------------------

def test_duplicate_start_state_is_rejected():
    ir = ConstraintIR(states=[State(0, False), State(0, True)], transitions=[], masks=[])
    with pytest.raises(ValidationError):
        Compiler(profile="deterministic").compile(ir, source_type="test")


def test_missing_start_state_is_rejected():
    ir = ConstraintIR(states=[State(1, True)], transitions=[], masks=[])
    with pytest.raises(ValidationError):
        Compiler(profile="deterministic").compile(ir, source_type="test")


# ---------------------------------------------------------------------------
# 3. Impossible transition indices (out-of-range for the binary format)
# ---------------------------------------------------------------------------

def test_state_id_exceeding_uint32_is_rejected_cleanly():
    ir = ConstraintIR(
        states=[State(0, False), State(2**32, True)],  # one past uint32 max
        transitions=[Transition(0, 0, 2**32)],
        masks=[MaskDescriptor(0, [1])],
    )
    with pytest.raises(ValidationError) as excinfo:
        ArtifactBuilder.build_binary(ir, _minimal_metadata())
    assert "out of range" in str(excinfo.value)
    # Must not leak the raw struct.error this used to crash with.
    assert not isinstance(excinfo.value, struct.error)


def test_equivalence_class_exceeding_uint16_is_rejected_cleanly():
    ir = ConstraintIR(
        states=[State(0, False), State(1, True)],
        transitions=[Transition(0, 2**16, 1)],  # one past uint16 max
        masks=[MaskDescriptor(2**16, [1])],
    )
    with pytest.raises(ValidationError):
        ArtifactBuilder.build_binary(ir, _minimal_metadata())


def test_negative_state_id_is_rejected_cleanly():
    ir = ConstraintIR(states=[State(0, False), State(-1, True)], transitions=[Transition(0, 0, -1)], masks=[MaskDescriptor(0, [1])])
    with pytest.raises(ValidationError):
        ArtifactBuilder.build_binary(ir, _minimal_metadata())


# ---------------------------------------------------------------------------
# 4. Unreachable accept states
# ---------------------------------------------------------------------------

def test_unreachable_accept_state_is_pruned_by_optimizing_profiles():
    ir = ConstraintIR(
        states=[State(0, False), State(1, True), State(2, True)],  # state 2 unreachable
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [1])],
    )
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="test")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    assert {s.id for s in reloaded_ir.states} == {0, 1}


def test_unreachable_accept_state_survives_debug_profile_without_crashing():
    # DebugProfile deliberately only runs ValidationPass (no Reachability/
    # Canonicalize) -- an unoptimized debug build may legitimately still
    # contain an unreachable state. This is not a "malformed artifact"; it
    # must compile and load without error, just without the pruning.
    ir = ConstraintIR(
        states=[State(0, False), State(1, True), State(2, True)],
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [1])],
    )
    bytecode, _ = Compiler(profile="debug").compile(ir, source_type="test")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    assert {s.id for s in reloaded_ir.states} == {0, 1, 2}


# ---------------------------------------------------------------------------
# 5. Unsupported-but-well-formed version fields
# ---------------------------------------------------------------------------

def test_well_formed_artifact_with_unsupported_layout_version_is_rejected():
    ir = ConstraintIR(states=[State(0, True)], transitions=[], masks=[])
    bytecode, _ = ArtifactBuilder.build_binary(ir, _minimal_metadata())

    # Splice a plausible-but-unsupported future layout version into an
    # otherwise well-formed, checksum-valid artifact. The header layout is:
    # magic(4) + ir_version(2) + layout_version(2) + ...; tamper only the
    # layout_version field, then recompute nothing else (the payload
    # checksum is independent of the header, so it still passes -- this
    # artifact is "well-formed" except for the one field under test).
    tampered = bytearray(bytecode)
    struct.pack_into("<H", tampered, 6, ARTIFACT_LAYOUT_VERSION + 1)

    with pytest.raises(ArtifactError, match="Unsupported artifact layout version"):
        ArtifactBuilder.load_binary(bytes(tampered))


# ---------------------------------------------------------------------------
# 6. Malformed-but-parseable metadata blocks
# ---------------------------------------------------------------------------

def test_valid_json_metadata_with_wrong_shape_does_not_crash_on_load():
    # Build a normal artifact, then splice in metadata JSON that is valid
    # JSON but has the wrong *shape* for what downstream code expects
    # (accepting_states as a string instead of a list, capabilities as a
    # list instead of a dict). load_binary() itself must not crash --
    # it only parses states/transitions/masks from their own binary
    # sections, not from metadata, so a malformed metadata shape must not
    # propagate into a wrong or crashing ConstraintIR.
    ir = ConstraintIR(
        states=[State(0, False), State(1, True)],
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [65])],
    )
    good_metadata = _minimal_metadata(accepting_states="not-a-list", capabilities=["not", "a", "dict"])
    bytecode, _ = ArtifactBuilder.build_binary(ir, good_metadata)

    reloaded_ir, reloaded_meta = ArtifactBuilder.load_binary(bytecode)
    # States/transitions/masks come from their own binary sections and must
    # be correct regardless of the malformed metadata shape.
    assert {s.id for s in reloaded_ir.states} == {0, 1}
    assert len(reloaded_ir.transitions) == 1
    # The malformed fields round-trip as-is (load_binary does not validate
    # metadata shape); consumers of `capabilities`/`accepting_states` are
    # responsible for their own validation. Documented, not silently wrong.
    assert reloaded_meta["accepting_states"] == "not-a-list"
    assert reloaded_meta["capabilities"] == ["not", "a", "dict"]


def test_missing_optional_metadata_keys_use_safe_defaults():
    ir = ConstraintIR(states=[State(0, True)], transitions=[], masks=[])
    sparse_metadata = {"compiler_version": "0.1.0"}  # everything else omitted
    bytecode, manifest = ArtifactBuilder.build_binary(ir, sparse_metadata)
    assert manifest["optimizer_profile"] == "balanced"
    assert manifest["capabilities"]["generation"] == "full"

    _, reloaded_meta = ArtifactBuilder.load_binary(bytecode)
    assert reloaded_meta["artifact_version"] == 1
