import pytest
import ctypes
import os
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler
from e8_runtime.c_api import e8_load, e8_destroy, e8_step, e8_verify, e8_allowed_tokens, e8_metadata, e8_current_state

@pytest.fixture
def boolean_bytecode() -> bytes:
    ir = ConstraintIR(
        version=1,
        states=[
            State(id=0, is_accepting=False),
            State(id=1, is_accepting=True),
        ],
        transitions=[
            Transition(from_state=0, equivalence_class_id=0, to_state=1)
        ],
        masks=[
            MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[100, 200])
        ],
        annotations={"name": "c_abi_boolean"}
    )
    compiler = Compiler(profile="deterministic")
    bytecode, _ = compiler.compile(ir)
    return bytecode

def test_c_api_execution_flow(boolean_bytecode):
    # Load
    size = len(boolean_bytecode)
    buf = ctypes.create_string_buffer(boolean_bytecode)
    buf_ptr = ctypes.cast(buf, ctypes.c_void_p).value
    
    handle = e8_load(buf_ptr, size)
    assert handle > 0, "C API load failed."
    
    # Metadata
    meta_bytes = e8_metadata(handle)
    assert meta_bytes is not None
    assert b"c_abi_boolean" in meta_bytes
    
    # Allowed tokens
    dest = (ctypes.c_uint32 * 5)()
    dest_ptr = ctypes.cast(dest, ctypes.c_void_p).value
    count = e8_allowed_tokens(handle, dest_ptr, 5)
    assert count == 2
    assert list(dest)[:2] == [100, 200]
    
    # Current state before stepping
    assert e8_current_state(handle) == 0

    # Step FSM
    stepped = e8_step(handle, 0)
    assert stepped is True, "FSM step failed."
    assert e8_current_state(handle) == 1

    # Verify sequence
    tokens = (ctypes.c_uint32 * 1)(100)
    tokens_ptr = ctypes.cast(tokens, ctypes.c_void_p).value
    verified = e8_verify(handle, tokens_ptr, 1)
    assert verified is True, "Verification failed."

    # Destroy
    e8_destroy(handle)
    # Invalid handle after destroy must report -1, not crash.
    assert e8_current_state(handle) == -1
