"""
TokenizerBridge: lifts a character-level Constraint IR (the DFA produced by
every e8_frontends/ frontend) to operate over a real tokenizer's vocabulary.

This closes the single biggest gap identified across the Phase III/IV
audits of this platform: every frontend and every runtime backend
(VerificationBackend, ExecutionBackend, StreamingRuntime, ReferenceRuntime)
operates on raw ASCII character ordinals via `ord(c)`, not real LLM tokens --
so none of it could actually constrain a real model's generation. This
module is the bridge that makes that possible, for the first time in this
codebase.

Algorithm
---------
For each DFA state S and for each vocabulary token T (decoded to its text
representation via `tokenizer.decode([token_id])`), walk T's characters one
at a time through the DFA starting at S. If every character has a valid
transition, T is a valid continuation from S, and the final state reached
is recorded. This is precomputed once per (IR, tokenizer) pair at load
time -- not on every generation step -- which is the actual implementation
of the "precompiled state masks, O(1) lookup after compilation" idea that
appeared throughout earlier planning documents for a different, older
module (`neuro_symbolic`) but was never built in this compiler platform.

Cost, measured honestly (see tests/test_e8_tokenizer_bridge.py and
docs/compatibility.md): precomputation is O(states * vocab_size *
average_token_length) -- decode-and-walk every vocabulary token once per
state. This is genuinely expensive for large vocabularies (Qwen's 151k
tokens) and many states; it is a one-time cost at artifact-load time, not a
per-generation-step cost, but it has not been optimized (no batching, no
caching of shared prefixes across states) -- see the "Known limitations"
section below.

Known limitations (documented, not silently mishandled):
  - Tokens whose decoded text is empty are never treated as a valid
    continuation from any state (no epsilon-like token moves).
  - Tokens containing characters outside the automaton's alphabet are
    naturally rejected by the character walk -- including byte-level BPE
    tokens that decode to a Unicode replacement character (U+FFFD) when a
    multi-byte sequence is split across token boundaries. This is correct
    behavior for a standalone single-token check, but means such a token
    could still be part of a *sequence* that jointly decodes validly in a
    real byte-level tokenizer; that joint case is not handled.
  - The tokenizer's EOS token (`tokenizer.eos_token_id`) is specially
    allowed as a "stay/terminate" transition from any accepting state
    (so generation can stop once the pattern is satisfied), and from no
    other state. All other special tokens are not special-cased and are
    handled like any other vocabulary entry (almost always rejected, since
    their decoded text rarely matches a plain-text automaton's alphabet).
  - No incremental/streaming precomputation: the full vocabulary is walked
    for every DFA state up front. For large automata (many states) and
    large vocabularies, this can be slow -- see the benchmark script this
    module ships with.
"""
from typing import Dict, List, Optional, Tuple

from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import BackendError


class TokenizerBridge:
    def __init__(self, ir: ConstraintIR, tokenizer, vocab_size: Optional[int] = None):
        self.ir = ir
        self.tokenizer = tokenizer
        self.accepting_states = {s.id for s in ir.states if s.is_accepting}
        self.all_state_ids = [s.id for s in ir.states]
        self.vocab_size = vocab_size if vocab_size is not None else len(tokenizer)
        self.eos_token_id = getattr(tokenizer, "eos_token_id", None)

        self._char_adj = self._build_char_adjacency()
        # token_transitions[state_id][token_id] = next_state_id
        self.token_transitions: Dict[int, Dict[int, int]] = {}
        self._precompute()
        self._validate_no_starved_states()

    def _validate_no_starved_states(self) -> None:
        # Found via real generation, not theoretical: a non-accepting state
        # with zero valid real-vocabulary token continuations produces an
        # all-(-inf) logits row. Left unchecked, greedy argmax over an
        # all-identical row still returns SOME index (typically 0), which
        # then fails BackendError one generation step later in
        # E8ConstrainedLogitsProcessor with a misleading "was this processor
        # attached from the first generated token?" message -- the real
        # cause (this tokenizer's vocabulary can't represent a required
        # character at all, e.g. a small/custom tokenizer missing single-byte
        # coverage) is upstream of that message. Fail here instead, at
        # construction time, with the real cause.
        for state in self.all_state_ids:
            if state in self.accepting_states:
                continue
            if not self.token_transitions.get(state):
                raise BackendError(
                    f"State {state} has zero valid token continuations in this tokenizer's "
                    f"vocabulary (vocab_size={self.vocab_size}). This pattern cannot be generated "
                    "with this tokenizer: no single real vocabulary token, when decoded and walked "
                    "character-by-character, forms a valid transition from this state. This usually "
                    "means the tokenizer's vocabulary doesn't cover a character required at this "
                    "position (common with small/truncated/custom tokenizers; unlikely with a full "
                    "byte-level BPE vocabulary like GPT-2's or Qwen's)."
                )

    def _build_char_adjacency(self) -> Dict[Tuple[int, int], int]:
        class_to_chars: Dict[int, List[int]] = {}
        for m in self.ir.masks:
            class_to_chars.setdefault(m.equivalence_class_id, []).extend(m.allowed_token_ids)
        adjacency: Dict[Tuple[int, int], int] = {}
        for t in self.ir.transitions:
            for char_ord in class_to_chars.get(t.equivalence_class_id, []):
                adjacency[(t.from_state, char_ord)] = t.to_state
        return adjacency

    def _walk_token_text(self, state: int, text: str) -> Optional[int]:
        if not text:
            return None
        current = state
        for ch in text:
            next_state = self._char_adj.get((current, ord(ch)))
            if next_state is None:
                return None
            current = next_state
        return current

    def _precompute(self) -> None:
        decoded_cache: List[Optional[str]] = [None] * self.vocab_size
        for token_id in range(self.vocab_size):
            try:
                decoded_cache[token_id] = self.tokenizer.decode([token_id])
            except Exception:
                decoded_cache[token_id] = None

        for state in self.all_state_ids:
            transitions_for_state: Dict[int, int] = {}
            for token_id, text in enumerate(decoded_cache):
                if not text:
                    continue
                next_state = self._walk_token_text(state, text)
                if next_state is not None:
                    transitions_for_state[token_id] = next_state
            if state in self.accepting_states and self.eos_token_id is not None:
                transitions_for_state[self.eos_token_id] = state
            self.token_transitions[state] = transitions_for_state

    def get_allowed_token_ids(self, state: int) -> List[int]:
        if state not in self.token_transitions:
            raise BackendError(f"State {state} is not a valid state in this bridge's ConstraintIR.")
        return sorted(self.token_transitions[state].keys())

    def step(self, state: int, token_id: int) -> Optional[int]:
        return self.token_transitions.get(state, {}).get(token_id)

    def is_accepting(self, state: int) -> bool:
        return state in self.accepting_states


class TokenizedExecutionBackend:
    """Stateful convenience wrapper over TokenizerBridge, matching the
    load/reset/step/get_allowed_mask shape of e8_runtime.backend.BaseBackend
    subclasses, but operating on real tokenizer token ids instead of
    character ordinals."""

    def __init__(self, tokenizer, vocab_size: Optional[int] = None):
        self.tokenizer = tokenizer
        self.vocab_size = vocab_size
        self.bridge: Optional[TokenizerBridge] = None
        self.current_state = 0
        self.history: List[int] = []

    def capabilities(self) -> Dict[str, str]:
        return {
            "generation": "full",
            "verification": "none",
            "streaming": "full",
            "batching": "none",
            "tokenizer_integration": "real_vocab",
        }

    def load(self, ir: ConstraintIR) -> None:
        self.bridge = TokenizerBridge(ir, self.tokenizer, vocab_size=self.vocab_size)
        self.reset()

    def reset(self) -> None:
        self.current_state = 0
        self.history = []

    def get_allowed_token_ids(self) -> List[int]:
        if self.bridge is None:
            raise BackendError("No ConstraintIR loaded in TokenizedExecutionBackend.")
        return self.bridge.get_allowed_token_ids(self.current_state)

    def step(self, token_id: int) -> bool:
        if self.bridge is None:
            raise BackendError("No ConstraintIR loaded in TokenizedExecutionBackend.")
        next_state = self.bridge.step(self.current_state, token_id)
        if next_state is None:
            return False
        self.history.append(self.current_state)
        self.current_state = next_state
        return True

    def is_accepted(self) -> bool:
        if self.bridge is None:
            return False
        return self.bridge.is_accepting(self.current_state)
