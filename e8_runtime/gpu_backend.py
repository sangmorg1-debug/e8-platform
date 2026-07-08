"""
GPU-backed mask application: precomputes a dense boolean mask tensor per DFA
state (on top of a TokenizerBridge's per-state allowed-token-id lists) so
applying a constraint to a real logits tensor during generation is a single
tensor operation, not a Python loop.

This closes the other half of the "no GPU backend" gap identified in the
Phase III/IV audits: `VerificationBackend`/`ExecutionBackend` are pure-Python
linear scans over Python lists with no tensor code at all. This module is
the first tensor/GPU-resident execution path in this platform.

Honesty note: mask *construction* (scatter allowed-token-ids into a dense
[vocab_size] tensor, once per state, at load time) still touches Python
lists; only mask *application* (the per-generation-step operation) is a
pure tensor op. See tests/test_e8_phase5_integration.py for measured
before/after latency numbers -- this is not a claim, it's benchmarked.

Batching note: `apply`/`apply_` mask a single [vocab_size] logits row for a
single state and were measured (scripts/benchmark_gpu_mask.py) to be
*slower* on CUDA than on CPU for that single-row case -- kernel-launch/
synchronize overhead dominates an unbatched op that small. `apply_batch`
exists because that's specifically the case where GPU should win: it
gathers each row's mask from a single stacked [num_states, vocab_size]
tensor (one `index_select`, no per-row Python loop) and applies all rows in
one `masked_fill_` call. See scripts/benchmark_batched_gpu_mask.py for
whether that theoretical advantage actually holds, measured, at various
batch sizes -- not assumed.
"""
from typing import Dict, Optional, Sequence

import torch

from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_core.errors import BackendError


class GPUTokenMaskCache:
    def __init__(self, bridge: TokenizerBridge, device: Optional[str] = None):
        self.bridge = bridge
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.masks: Dict[int, torch.Tensor] = {}
        self._state_to_row: Dict[int, int] = {}
        self._build_masks()

    def _build_masks(self) -> None:
        stacked = torch.zeros(
            len(self.bridge.all_state_ids), self.bridge.vocab_size, dtype=torch.bool, device=self.device
        )
        for row, state in enumerate(self.bridge.all_state_ids):
            allowed = self.bridge.get_allowed_token_ids(state)
            if allowed:
                idx = torch.tensor(allowed, dtype=torch.long, device=self.device)
                stacked[row, idx] = True
            self._state_to_row[state] = row
        self._stacked_masks = stacked
        self.masks = {state: stacked[row] for state, row in self._state_to_row.items()}

    def get_mask(self, state: int) -> torch.Tensor:
        if state not in self.masks:
            raise BackendError(f"State {state} has no precomputed GPU mask.")
        return self.masks[state]

    def apply(self, logits: torch.Tensor, state: int) -> torch.Tensor:
        """Returns a new tensor with disallowed positions set to -inf."""
        mask = self.get_mask(state)
        return logits.masked_fill(~mask, float("-inf"))

    def apply_(self, logits: torch.Tensor, state: int) -> torch.Tensor:
        """In-place variant of apply()."""
        mask = self.get_mask(state)
        logits.masked_fill_(~mask, float("-inf"))
        return logits

    def _rows_for_states(self, states: Sequence[int]) -> torch.Tensor:
        try:
            rows = [self._state_to_row[s] for s in states]
        except KeyError as exc:
            raise BackendError(f"State {exc.args[0]} has no precomputed GPU mask.") from None
        return torch.tensor(rows, dtype=torch.long, device=self.device)

    def apply_batch(self, logits: torch.Tensor, states: Sequence[int]) -> torch.Tensor:
        """Batched variant: logits is [batch_size, vocab_size], states is a
        per-row list of DFA state ids. Gathers all rows' masks with one
        index_select and masks the whole batch with one masked_fill_ call --
        no Python loop over the batch dimension."""
        if logits.shape[0] != len(states):
            raise BackendError(
                f"logits batch dimension ({logits.shape[0]}) does not match len(states) ({len(states)})."
            )
        row_idx = self._rows_for_states(states)
        mask_batch = self._stacked_masks.index_select(0, row_idx)
        return logits.masked_fill(~mask_batch, float("-inf"))

    def apply_batch_(self, logits: torch.Tensor, states: Sequence[int]) -> torch.Tensor:
        """In-place variant of apply_batch()."""
        if logits.shape[0] != len(states):
            raise BackendError(
                f"logits batch dimension ({logits.shape[0]}) does not match len(states) ({len(states)})."
            )
        row_idx = self._rows_for_states(states)
        mask_batch = self._stacked_masks.index_select(0, row_idx)
        logits.masked_fill_(~mask_batch, float("-inf"))
        return logits
