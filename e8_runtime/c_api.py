import ctypes
from typing import Optional
from e8_core.artifact_builder import ArtifactBuilder
from e8_runtime.backend import ExecutionBackend, VerificationBackend

class E8EngineStruct(ctypes.Structure):
    pass

class CEngineWrapper:
    def __init__(self, bytecode: bytes):
        self.ir, self.metadata = ArtifactBuilder.load_binary(bytecode)
        self.execution = ExecutionBackend()
        self.execution.load(self.ir)
        self.verification = VerificationBackend()
        self.verification.load(self.ir)

# Global registry matching pseudo-pointers to wrapper instances
_engine_registry = {}
_next_handle_id = 1

def e8_load(bytecode_ptr, size: int) -> Optional[int]:
    global _next_handle_id
    if not bytecode_ptr:
        return 0
    try:
        # Resolve bytes from memory buffer
        bytecode = ctypes.string_at(bytecode_ptr, size)
        engine = CEngineWrapper(bytecode)
        handle = _next_handle_id
        _engine_registry[handle] = engine
        _next_handle_id += 1
        return handle
    except Exception:
        return 0

def e8_destroy(handle: int) -> None:
    if handle in _engine_registry:
        del _engine_registry[handle]

def e8_step(handle: int, equivalence_class_id: int) -> bool:
    engine = _engine_registry.get(handle)
    if not engine:
        return False
    try:
        next_state = None
        for t in engine.execution.ir.transitions:
            if t.from_state == engine.execution.current_state and t.equivalence_class_id == equivalence_class_id:
                next_state = t.to_state
                break
        if next_state is None:
            return False
        engine.execution.history.append(engine.execution.current_state)
        engine.execution.current_state = next_state
        return True
    except Exception:
        return False

def e8_verify(handle: int, token_ids_ptr, length: int) -> bool:
    engine = _engine_registry.get(handle)
    if not engine or not token_ids_ptr:
        return False
    try:
        # Read array of token_ids
        ArrayType = ctypes.c_uint32 * length
        arr = ArrayType.from_address(token_ids_ptr)
        tokens = list(arr)
        engine.verification.reset()
        return engine.verification.verify_sequence(tokens)
    except Exception:
        return False

def e8_allowed_tokens(handle: int, dest_tokens_ptr, dest_capacity: int) -> int:
    engine = _engine_registry.get(handle)
    if not engine or not dest_tokens_ptr:
        return 0
    try:
        allowed = engine.execution.get_allowed_mask()
        count = min(len(allowed), dest_capacity)
        ArrayType = ctypes.c_uint32 * count
        dest_arr = ArrayType.from_address(dest_tokens_ptr)
        for i in range(count):
            dest_arr[i] = allowed[i]
        return count
    except Exception:
        return 0

def e8_current_state(handle: int) -> int:
    """Returns the ExecutionBackend's current FSM state (the state driven by
    e8_step). Returns -1 if the handle is invalid. Additive C ABI entrypoint
    (see docs/API_FREEZE.md) added to support backend-equivalence testing
    that needs to compare final states across backends, not just
    accept/reject and allowed-mask outcomes."""
    engine = _engine_registry.get(handle)
    if not engine:
        return -1
    return engine.execution.current_state

def e8_metadata(handle: int) -> Optional[bytes]:
    engine = _engine_registry.get(handle)
    if not engine:
        return None
    import json
    try:
        meta_str = json.dumps(engine.metadata)
        return meta_str.encode("utf-8")
    except Exception:
        return None
