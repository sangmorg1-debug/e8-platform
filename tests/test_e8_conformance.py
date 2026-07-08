import pytest
import json
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_runtime.backend import VerificationBackend, ExecutionBackend

@pytest.fixture
def boolean_ir() -> ConstraintIR:
    # A simple DFA validating JSON boolean values: "true" (eq_classes: 0,1,2,3) or "false" (eq_classes: 4,5,6,7,3)
    # Conforms to RFC-0002 sample
    return ConstraintIR(
        version=1,
        metadata={"name": "json_boolean"},
        states=[
            State(id=0, is_accepting=False),
            State(id=1, is_accepting=False),
            State(id=2, is_accepting=False),
            State(id=3, is_accepting=False),
            State(id=4, is_accepting=True),
            State(id=5, is_accepting=False),
            State(id=6, is_accepting=False),
            State(id=7, is_accepting=False),
            State(id=8, is_accepting=False),
            State(id=9, is_accepting=True),
        ],
        transitions=[
            Transition(from_state=0, equivalence_class_id=0, to_state=1),
            Transition(from_state=1, equivalence_class_id=1, to_state=2),
            Transition(from_state=2, equivalence_class_id=2, to_state=3),
            Transition(from_state=3, equivalence_class_id=3, to_state=4),
            Transition(from_state=0, equivalence_class_id=4, to_state=5),
            Transition(from_state=5, equivalence_class_id=5, to_state=6),
            Transition(from_state=6, equivalence_class_id=6, to_state=7),
            Transition(from_state=7, equivalence_class_id=7, to_state=8),
            Transition(from_state=8, equivalence_class_id=3, to_state=9),
        ],
        masks=[
            MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[116]), # 't'
            MaskDescriptor(equivalence_class_id=1, allowed_token_ids=[114]), # 'r'
            MaskDescriptor(equivalence_class_id=2, allowed_token_ids=[117]), # 'u'
            MaskDescriptor(equivalence_class_id=3, allowed_token_ids=[101]), # 'e'
            MaskDescriptor(equivalence_class_id=4, allowed_token_ids=[102]), # 'f'
            MaskDescriptor(equivalence_class_id=5, allowed_token_ids=[97]),  # 'a'
            MaskDescriptor(equivalence_class_id=6, allowed_token_ids=[108]), # 'l'
            MaskDescriptor(equivalence_class_id=7, allowed_token_ids=[115]), # 's'
        ],
        annotations={"source_rule": "JSON_BOOLEAN"}
    )

def test_compiler_pipeline_compiles_and_reproduces_byte_for_byte(boolean_ir):
    compiler = Compiler(profile="deterministic")
    
    # Check capabilities
    caps = compiler.capabilities()
    assert caps["deterministic"] is True
    assert "balanced" in caps["profiles"]

    # Compile once
    bytecode_1, manifest_1 = compiler.compile(boolean_ir, source_type="json")
    
    # Compile twice (should be byte-for-byte identical in deterministic mode)
    bytecode_2, manifest_2 = compiler.compile(boolean_ir, source_type="json")
    
    assert bytecode_1 == bytecode_2
    assert manifest_1["checksum"] == manifest_2["checksum"]
    assert manifest_1["magic"] == "E8C\x00"

def test_artifact_builder_packing_and_integrity(boolean_ir):
    compiler = Compiler(profile="balanced")
    bytecode, manifest = compiler.compile(boolean_ir, source_type="json")

    # Load bytecode back
    loaded_ir, loaded_meta = ArtifactBuilder.load_binary(bytecode)
    
    assert loaded_ir.version == 1
    assert loaded_meta["optimizer_profile"] == "balanced"
    
    # Reconstructed states checks
    states_dict = {s.id: s for s in loaded_ir.states}
    assert states_dict[7].is_accepting is True
    assert states_dict[9].is_accepting is True
    assert states_dict[0].is_accepting is False

def test_verification_backend_transitions(boolean_ir):
    backend = VerificationBackend()
    backend.load(boolean_ir)
    
    # "true" -> [116, 114, 117, 101]
    assert backend.verify_sequence([116, 114, 117, 101]) is True
    assert backend.is_accepted() is True
    
    # "false" -> [102, 97, 108, 115, 101]
    assert backend.verify_sequence([102, 97, 108, 115, 101]) is True
    assert backend.is_accepted() is True

    # Invalid sequence: "fal" (incomplete)
    assert backend.verify_sequence([102, 97, 108]) is False
    assert backend.is_accepted() is False
    
    # Invalid sequence: "trua" (invalid transitions)
    assert backend.verify_sequence([116, 114, 117, 97]) is False
    assert backend.is_accepted() is False

def test_execution_backend_mask_lookups(boolean_ir):
    backend = ExecutionBackend()
    backend.load(boolean_ir)
    
    # Start state 0 allowed masks: 't' (116) or 'f' (102)
    mask = backend.get_allowed_mask()
    assert mask == [102, 116]
    
    # Transition on 't'
    assert backend.step(116) is True
    assert backend.current_state == 1
    
    # State 1 allowed masks: 'r' (114)
    assert backend.get_allowed_mask() == [114]
    
    # Invalid transition check
    assert backend.step(97) is False  # 'a' not allowed in state 1
