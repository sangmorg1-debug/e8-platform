from typing import Dict, Any, Optional, List
from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import BackendError

class BaseBackend:
    def __init__(self):
        self.ir: Optional[ConstraintIR] = None
        self.current_state: int = 0
        self.history: List[int] = []

    def load(self, ir: ConstraintIR) -> None:
        self.ir = ir
        self.reset()

    def reset(self) -> None:
        self.current_state = 0
        self.history.clear()

    def capabilities(self) -> Dict[str, Any]:
        raise NotImplementedError()

class VerificationBackend(BaseBackend):
    def capabilities(self) -> Dict[str, Any]:
        return {
            "generation": "none",
            "verification": "full",
            "streaming": "partial",
            "batching": "none"
        }

    def verify_token(self, token_id: int) -> bool:
        if self.ir is None:
            raise BackendError("No ConstraintIR loaded in VerificationBackend.")
            
        # Find equivalence class that contains this token_id
        eq_class: Optional[int] = None
        for mask in self.ir.masks:
            if token_id in mask.allowed_token_ids:
                eq_class = mask.equivalence_class_id
                break
                
        if eq_class is None:
            return False
            
        # Find transition from current_state matching eq_class
        next_state: Optional[int] = None
        for t in self.ir.transitions:
            if t.from_state == self.current_state and t.equivalence_class_id == eq_class:
                next_state = t.to_state
                break
                
        if next_state is None:
            return False
            
        self.history.append(self.current_state)
        self.current_state = next_state
        return True

    def verify_sequence(self, token_ids: List[int]) -> bool:
        self.reset()
        for tok in token_ids:
            if not self.verify_token(tok):
                return False
        return self.is_accepted()

    def is_accepted(self) -> bool:
        if self.ir is None:
            return False
        for s in self.ir.states:
            if s.id == self.current_state:
                return s.is_accepting
        return False

class ExecutionBackend(BaseBackend):
    def capabilities(self) -> Dict[str, Any]:
        return {
            "generation": "full",
            "verification": "none",
            "streaming": "full",
            "batching": "none"
        }

    def get_allowed_mask(self) -> List[int]:
        if self.ir is None:
            raise BackendError("No ConstraintIR loaded in ExecutionBackend.")
            
        # Find all allowed equivalence classes from current_state
        allowed_classes = set()
        for t in self.ir.transitions:
            if t.from_state == self.current_state:
                allowed_classes.add(t.equivalence_class_id)
                
        # Aggregate allowed token IDs
        allowed_tokens = []
        for mask in self.ir.masks:
            if mask.equivalence_class_id in allowed_classes:
                allowed_tokens.extend(mask.allowed_token_ids)
                
        return sorted(list(set(allowed_tokens)))

    def step(self, token_id: int) -> bool:
        if self.ir is None:
            raise BackendError("No ConstraintIR loaded in ExecutionBackend.")
            
        # Find equivalence class
        eq_class: Optional[int] = None
        for mask in self.ir.masks:
            if token_id in mask.allowed_token_ids:
                eq_class = mask.equivalence_class_id
                break
                
        if eq_class is None:
            return False
            
        # Find transition
        next_state: Optional[int] = None
        for t in self.ir.transitions:
            if t.from_state == self.current_state and t.equivalence_class_id == eq_class:
                next_state = t.to_state
                break
                
        if next_state is None:
            return False
            
        self.history.append(self.current_state)
        self.current_state = next_state
        return True
