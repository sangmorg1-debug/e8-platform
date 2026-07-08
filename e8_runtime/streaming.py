"""
StreamingRuntime: incremental verification for tokens arriving one at a time
(e.g. over an SSE/WebSocket stream), without requiring the full sequence
upfront.

This closes a real naming/capability gap found while building the Phase
III.5 backend-equivalence matrix: earlier planning documents (outside this
repo) named a "StreamingRuntime" and a "DecoderRuntime" as two of the five
backends in the equivalence matrix, but neither existed -- only
`VerificationBackend` (whole-sequence `verify_sequence()`) and
`ExecutionBackend` (`step()`/`get_allowed_mask()`, which already fills the
"decoder" role since generation loops call it per-token) existed.

Rather than add a `DecoderRuntime` that would just be a thin rename of
`ExecutionBackend` with no new behavior, only the genuinely new capability
is built here: `StreamingRuntime` distinguishes four states as tokens
arrive --

    EMPTY        -- no tokens fed yet
    VALID_PREFIX -- accepted so far, not yet in an accepting state, and at
                    least one continuation remains possible
    ACCEPTED     -- currently in an accepting state (may still accept more
                    tokens, e.g. under a Kleene star)
    REJECTED     -- either an out-of-language token was fed, or the
                    automaton has reached a dead end (not accepting, and no
                    outgoing transition can ever lead to acceptance again)

The REJECTED-via-dead-end case is the actual new capability:
`VerificationBackend.verify_sequence()` only reports true/false at the very
end, without telling the caller *when* the sequence became unrecoverable.
`StreamingRuntime.feed()` reports it immediately, which is what a real
streaming validator (bail out early, stop generating) actually needs.
"""
from enum import Enum
from typing import Dict, Any, List, Optional

from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import BackendError


class StreamStatus(str, Enum):
    EMPTY = "empty"
    VALID_PREFIX = "valid_prefix"
    ACCEPTED = "accepted"
    REJECTED = "rejected"


class StreamingRuntime:
    def __init__(self) -> None:
        self.ir: Optional[ConstraintIR] = None
        self.current_state: int = 0
        self.status: StreamStatus = StreamStatus.EMPTY
        self.history: List[int] = []
        # Precomputed once per load(): which states can reach an accept
        # state at all. A state outside this set is a dead end regardless
        # of what token arrives next.
        self._can_reach_accept: set = set()

    def capabilities(self) -> Dict[str, Any]:
        return {
            "generation": "none",
            "verification": "full",
            "streaming": "full",
            "batching": "none",
        }

    def _require_ir(self) -> ConstraintIR:
        if self.ir is None:
            raise BackendError("No ConstraintIR loaded in StreamingRuntime.")
        return self.ir

    def load(self, ir: ConstraintIR) -> None:
        self.ir = ir
        reverse_adj: Dict[int, List[int]] = {}
        for t in ir.transitions:
            reverse_adj.setdefault(t.to_state, []).append(t.from_state)
        accepting = [s.id for s in ir.states if s.is_accepting]
        can_reach = set(accepting)
        queue = list(accepting)
        while queue:
            curr = queue.pop()
            for prev in reverse_adj.get(curr, []):
                if prev not in can_reach:
                    can_reach.add(prev)
                    queue.append(prev)
        self._can_reach_accept = can_reach
        self.reset()

    def reset(self) -> None:
        self.current_state = 0
        self.history = []
        # EMPTY is a distinct, observable status (nothing fed yet) -- do not
        # immediately recompute it away to VALID_PREFIX/ACCEPTED here. The
        # first feed() call establishes the real status from state 0.
        self.status = StreamStatus.EMPTY

    def _is_accepting(self, state_id: int) -> bool:
        ir = self._require_ir()
        for s in ir.states:
            if s.id == state_id:
                return s.is_accepting
        return False

    def _recompute_status(self) -> None:
        if self.status == StreamStatus.REJECTED:
            return
        if self._is_accepting(self.current_state):
            self.status = StreamStatus.ACCEPTED
        elif self.current_state in self._can_reach_accept:
            self.status = StreamStatus.VALID_PREFIX
        else:
            # Not accepting, and no path from here can ever reach an
            # accepting state -- a dead end, detected immediately rather
            # than only after the caller gives up feeding more tokens.
            self.status = StreamStatus.REJECTED

    def feed(self, token_id: int) -> StreamStatus:
        ir = self._require_ir()
        if self.status == StreamStatus.REJECTED:
            return self.status  # sticky

        eq_class: Optional[int] = None
        for mask in ir.masks:
            if token_id in mask.allowed_token_ids:
                eq_class = mask.equivalence_class_id
                break

        if eq_class is None:
            self.status = StreamStatus.REJECTED
            return self.status

        next_state: Optional[int] = None
        for t in ir.transitions:
            if t.from_state == self.current_state and t.equivalence_class_id == eq_class:
                next_state = t.to_state
                break

        if next_state is None:
            self.status = StreamStatus.REJECTED
            return self.status

        self.history.append(self.current_state)
        self.current_state = next_state
        self._recompute_status()
        return self.status

    def feed_sequence(self, token_ids: List[int]) -> StreamStatus:
        self.reset()
        for tok in token_ids:
            if self.feed(tok) == StreamStatus.REJECTED:
                break
        return self.status
