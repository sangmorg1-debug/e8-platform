"""
ReferenceRuntime: a deliberately naive, obviously-correct interpreter for
Constraint IR, used purely as a ground-truth oracle for backend-equivalence
testing.

Earlier planning documents (outside this repo) described a "Canonical
Reference Interpreter" that every other backend (Decoder/Streaming/
Verification runtimes, the C ABI) would be checked against. No such class
existed anywhere in the codebase -- this is the real implementation.

Design goals, in priority order:
  1. Obviously correct over fast. No caching, no precomputed indices --
     every lookup is recomputed from the raw ConstraintIR on every call.
  2. Independent of VerificationBackend/ExecutionBackend's implementation
     shape, so a shared bug in "the linear-scan approach" is less likely to
     be masked by testing a backend against itself.
  3. Stricter than the production backends where the IR's own invariants
     are ambiguous: if a token maps to more than one equivalence class that
     both have a transition out of the current state, that's a genuinely
     ambiguous automaton and this raises rather than silently picking one
     (the production backends silently take the first match in list order).
"""
from typing import Any, Dict, List, Optional

from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import BackendError


class AmbiguousTransitionError(BackendError):
    """Raised when a token resolves to more than one equivalence class with
    a valid outgoing transition from the current state -- the automaton
    does not have a well-defined next state for this token."""


class ReferenceRuntime:
    def __init__(self) -> None:
        self.ir: Optional[ConstraintIR] = None
        self.current_state: int = 0
        self.history: List[int] = []

    def capabilities(self) -> Dict[str, Any]:
        return {
            "generation": "full",
            "verification": "full",
            "streaming": "full",
            "batching": "none",
            "role": "reference-oracle",
        }

    def load(self, ir: ConstraintIR) -> None:
        self.ir = ir
        self.reset()

    def reset(self) -> None:
        self.current_state = 0
        self.history = []

    def _require_ir(self) -> ConstraintIR:
        if self.ir is None:
            raise BackendError("No ConstraintIR loaded in ReferenceRuntime.")
        return self.ir

    def _equivalence_classes_for_token(self, token_id: int) -> List[int]:
        # Recomputed from scratch on every call -- no caching by design.
        ir = self._require_ir()
        classes = []
        for mask in ir.masks:
            if token_id in mask.allowed_token_ids:
                classes.append(mask.equivalence_class_id)
        return classes

    def _transitions_from(self, state_id: int) -> List[Any]:
        ir = self._require_ir()
        return [t for t in ir.transitions if t.from_state == state_id]

    def step(self, token_id: int) -> bool:
        classes = self._equivalence_classes_for_token(token_id)
        candidates = [t for t in self._transitions_from(self.current_state) if t.equivalence_class_id in classes]
        if len(candidates) == 0:
            return False
        if len(candidates) > 1:
            raise AmbiguousTransitionError(
                f"Token {token_id} resolves to {len(candidates)} valid transitions "
                f"from state {self.current_state}: {[(c.equivalence_class_id, c.to_state) for c in candidates]}. "
                f"The automaton does not have a well-defined next state for this token."
            )
        self.history.append(self.current_state)
        self.current_state = candidates[0].to_state
        return True

    def verify_sequence(self, token_ids: List[int]) -> bool:
        self.reset()
        for tok in token_ids:
            if not self.step(tok):
                return False
        return self.is_accepted()

    def is_accepted(self) -> bool:
        ir = self._require_ir()
        for s in ir.states:
            if s.id == self.current_state:
                return s.is_accepting
        return False

    def get_allowed_mask(self) -> List[int]:
        ir = self._require_ir()
        allowed_classes = {t.equivalence_class_id for t in self._transitions_from(self.current_state)}
        tokens = set()
        for mask in ir.masks:
            if mask.equivalence_class_id in allowed_classes:
                tokens.update(mask.allowed_token_ids)
        return sorted(tokens)
