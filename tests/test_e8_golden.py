import pytest
import os
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler

@pytest.fixture
def boolean_ir() -> ConstraintIR:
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

def test_golden_artifact_reproducibility(boolean_ir):
    golden_path = os.path.join(os.path.dirname(__file__), "../e8-bench/golden/json_boolean.e8c")
    assert os.path.exists(golden_path), "Golden reference artifact does not exist."
    
    with open(golden_path, "rb") as f:
        expected_bytecode = f.read()
        
    compiler = Compiler(profile="deterministic")
    actual_bytecode, _ = compiler.compile(boolean_ir, source_type="json")
    
    assert actual_bytecode == expected_bytecode, "Bytecode regression detected: Compiled bytes do not match golden reference."
