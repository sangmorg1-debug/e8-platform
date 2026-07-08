"""
Specification Traceability Matrix (real implementation).

An earlier planning document (outside this repo) presented a table mapping
normative requirement IDs (IR-001, IR-002, IR-003, E8C-014) to specific test
function names -- none of those functions existed anywhere in the repo. This
file makes those links real: every test here is tagged with
`@pytest.mark.requirement(...)` and documented in docs/spec_traceability.md,
which is generated to match this file (see scripts/generate_traceability.py).
"""
import pytest

from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.pass_manager import IRValidator, CanonicalizePass, ReachabilityPass
from e8_core.errors import ValidationError
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder


@pytest.mark.requirement("IR-001")
def test_ir_start_state():
    """IR-001: There SHALL be exactly one start state with ID 0."""
    # Missing state 0 -> rejected.
    ir_missing = ConstraintIR(states=[State(1, True)], transitions=[], masks=[])
    with pytest.raises(ValidationError):
        IRValidator.validate(ir_missing)

    # Duplicate state IDs (including a duplicate 0) -> rejected.
    ir_dupe = ConstraintIR(states=[State(0, False), State(0, True)], transitions=[], masks=[])
    with pytest.raises(ValidationError):
        IRValidator.validate(ir_dupe)

    # Exactly one state with ID 0 -> accepted.
    ir_ok = ConstraintIR(states=[State(0, True)], transitions=[], masks=[])
    IRValidator.validate(ir_ok)  # must not raise


@pytest.mark.requirement("IR-002")
def test_canonical_path():
    """IR-002: State numbering SHALL be deterministic and sequential after
    CanonicalizePass -- running it twice on the same IR (or on two
    structurally-identical IRs) must yield identical state numbering."""
    def build():
        return ConstraintIR(
            states=[State(0, False), State(5, False), State(2, True)],
            transitions=[Transition(0, 0, 5), Transition(5, 1, 2)],
            masks=[MaskDescriptor(0, [1]), MaskDescriptor(1, [2])],
        )

    ir_a = CanonicalizePass().run(build())
    ir_b = CanonicalizePass().run(build())

    ids_a = [s.id for s in ir_a.states]
    ids_b = [s.id for s in ir_b.states]
    assert ids_a == ids_b == sorted(ids_a)
    assert ids_a == list(range(len(ids_a))), "state IDs must be sequential starting at 0"


@pytest.mark.requirement("IR-003")
def test_reachability():
    """IR-003: All states in optimized IR SHALL be reachable from start."""
    ir = ConstraintIR(
        states=[State(0, False), State(1, True), State(99, False)],  # 99 is unreachable
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [1])],
    )
    optimized = ReachabilityPass().run(ir)
    reachable_ids = {s.id for s in optimized.states}
    assert 99 not in reachable_ids
    assert reachable_ids == {0, 1}


@pytest.mark.requirement("E8C-014")
def test_artifact_metadata():
    """E8C-014: Package metadata SHALL contain the compiler and artifact
    versions."""
    ir = ConstraintIR(
        states=[State(0, False), State(1, True)],
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [65])],
    )
    bytecode, manifest = Compiler(profile="deterministic").compile(ir, source_type="test")
    assert "compiler_version" in manifest
    assert "artifact_version" in manifest
    assert "artifact_layout_version" in manifest

    _, reloaded_manifest = ArtifactBuilder.load_binary(bytecode)
    assert "compiler_version" in reloaded_manifest
    assert "artifact_version" in reloaded_manifest
