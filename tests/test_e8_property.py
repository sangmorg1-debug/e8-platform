import pytest
import os
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder

@pytest.fixture
def test_ir() -> ConstraintIR:
    return ConstraintIR(
        version=1,
        states=[
            State(id=0, is_accepting=False),
            State(id=1, is_accepting=True),
        ],
        transitions=[
            Transition(from_state=0, equivalence_class_id=0, to_state=1)
        ],
        masks=[
            MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[100])
        ],
        metadata={"name": "property_test_ir"}
    )

def test_compile_idempotency_and_stable_hash(test_ir):
    compiler = Compiler(profile="deterministic")
    bytecode1, manifest1 = compiler.compile(test_ir, source_type="json")
    bytecode2, manifest2 = compiler.compile(test_ir, source_type="json")
    
    assert bytecode1 == bytecode2, "Deterministic compilation failed: bytecode outputs differ."
    assert manifest1["checksum"] == manifest2["checksum"], "Manifest checksums differ."

def test_serialize_deserialize_roundtrip(test_ir):
    compiler = Compiler(profile="deterministic")
    bytecode1, _ = compiler.compile(test_ir)
    
    ir_loaded1, meta1 = ArtifactBuilder.load_binary(bytecode1)
    bytecode2, _ = ArtifactBuilder.build_binary(ir_loaded1, meta1)
    
    assert bytecode1 == bytecode2, "Round-trip serialization failed to produce identical bytes."

def test_identical_runtime_state_load(test_ir):
    compiler = Compiler(profile="deterministic")
    bytecode, _ = compiler.compile(test_ir)
    
    ir_load1, _ = ArtifactBuilder.load_binary(bytecode)
    ir_load2, _ = ArtifactBuilder.load_binary(bytecode)
    
    assert [s.id for s in ir_load1.states] == [s.id for s in ir_load2.states]
    assert [s.is_accepting for s in ir_load1.states] == [s.is_accepting for s in ir_load2.states]
    assert len(ir_load1.transitions) == len(ir_load2.transitions)
