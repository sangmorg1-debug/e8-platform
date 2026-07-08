import pytest
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler
from e8_runtime.backend import VerificationBackend

@pytest.fixture
def unoptimized_ir() -> ConstraintIR:
    # A DFA containing redundant and unreachable states/transitions
    return ConstraintIR(
        version=1,
        states=[
            State(id=0, is_accepting=False),
            State(id=1, is_accepting=False),
            State(id=2, is_accepting=True),
            State(id=3, is_accepting=False), # Dead end state
            State(id=4, is_accepting=True),  # Unreachable accepting state
        ],
        transitions=[
            Transition(from_state=0, equivalence_class_id=0, to_state=1),
            Transition(from_state=1, equivalence_class_id=1, to_state=2),
            Transition(from_state=0, equivalence_class_id=2, to_state=3),
        ],
        masks=[
            MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[100]),
            MaskDescriptor(equivalence_class_id=1, allowed_token_ids=[200]),
            MaskDescriptor(equivalence_class_id=2, allowed_token_ids=[300]),
        ],
        metadata={"name": "unoptimized"}
    )

def test_differential_optimizer_correctness(unoptimized_ir):
    # Setup verifier for unoptimized DFA
    verifier_before = VerificationBackend()
    verifier_before.load(unoptimized_ir)
    
    # Run optimizer (speed/balanced profile runs reachability pass to prune state 3 and 4)
    compiler = Compiler(profile="balanced")
    bytecode, _ = compiler.compile(unoptimized_ir)
    
    from e8_core.artifact_builder import ArtifactBuilder
    optimized_ir, _ = ArtifactBuilder.load_binary(bytecode)
    
    # Setup verifier for optimized DFA
    verifier_after = VerificationBackend()
    verifier_after.load(optimized_ir)
    
    # Define test suite of accepted and rejected sequences
    test_cases = [
        # Expected accepted
        ([100, 200], True),
        # Expected rejected
        ([100], False),
        ([100, 100], False),
        ([300], False),
        ([300, 100], False)
    ]
    
    for tokens, expected_acceptance in test_cases:
        verifier_before.reset()
        verifier_after.reset()
        
        acc_before = verifier_before.verify_sequence(tokens)
        acc_after = verifier_after.verify_sequence(tokens)
        
        assert acc_before == acc_after, f"Differential behavioral divergence on sequence: {tokens}"
        assert acc_after == expected_acceptance, f"Behavioral mismatch on sequence: {tokens}"
