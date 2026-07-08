"""
HuggingFace `transformers` LogitsProcessor integration: the actual point of
contact between this platform's Constraint IR and a real `model.generate()`
call.

Design
-------
`transformers.LogitsProcessor.__call__(input_ids, scores)` is called once
per generation step, once per batch row, and receives `input_ids` as the
*entire* sequence generated so far (prompt + continuation) -- not just the
newest token. There is no place to stash "current DFA state" that transformers
will thread through for us, and beam search can reorder/duplicate rows
between steps. So instead of maintaining incremental per-row state that could
desync from a reordering beam search does internally, this processor
recomputes each row's DFA state from scratch every call by replaying that
row's post-prompt tokens through the (fast, O(1)-per-step) TokenizerBridge.
This trades a small amount of redundant replay work for correctness that
holds under beam search and batch reordering.

If a row's post-prompt tokens do not form a valid path through the DFA
(e.g. this processor was not attached from the first generated token, or a
different processor already emitted an off-schema token), we raise
BackendError rather than silently leaving that row's scores unconstrained --
consistent with this platform's fail-closed error-handling pattern
elsewhere (e8_cli/certification.py, e8_cli/registry.py).

vocab_size pitfall (found via real Qwen benchmarking, not theoretical):
`scores` from `model.generate()` is exactly as wide as the model's actual
output/lm_head dimension (`model.config.vocab_size`), which is NOT always
`len(tokenizer)`. Qwen1.5-0.5B is a concrete example: `len(tokenizer)` is
151646 but `model.config.vocab_size` (and the real logits width) is 151936
-- the lm_head is padded for hardware efficiency. Defaulting to
`len(tokenizer)` (as this class did before this was caught) builds a mask
tensor of the wrong width and `apply_batch` crashes with an opaque
tensor-shape RuntimeError deep inside `masked_fill`. Pass `model` (or an
explicit `vocab_size`) so this class can size its masks to match the real
logits width -- padding token ids beyond the tokenizer's real vocabulary
are simply never allowed by any state, which is correct.

device pitfall (also found by actually running a plain CPU-model example,
not theoretical): `GPUTokenMaskCache` defaults to CUDA whenever it's
available, regardless of which device the model itself is on. A model left
on CPU (the default -- `model.to("cuda")` is opt-in, not automatic) plus a
mask cache defaulting to CUDA produces a `RuntimeError: expected self and
mask to be on the same device`. Passing `model` also fixes this: device is
read from the model's own parameters, matching wherever the caller actually
placed it, rather than assumed.
"""
from typing import Optional

import torch
from transformers import LogitsProcessor

from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import BackendError
from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_runtime.gpu_backend import GPUTokenMaskCache


class E8ConstrainedLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        ir: ConstraintIR,
        tokenizer,
        prompt_length: int,
        device: Optional[str] = None,
        vocab_size: Optional[int] = None,
        model=None,
    ):
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        if vocab_size is None and model is not None:
            vocab_size = getattr(model.config, "vocab_size", None)
        if device is None and model is not None:
            try:
                device = str(next(model.parameters()).device)
            except (StopIteration, AttributeError):
                pass
        self.bridge = TokenizerBridge(ir, tokenizer, vocab_size=vocab_size)
        self.mask_cache = GPUTokenMaskCache(self.bridge, device=device)

    def _state_for_row(self, generated_ids) -> int:
        state = 0
        for tid in generated_ids:
            next_state = self.bridge.step(state, int(tid))
            if next_state is None:
                raise BackendError(
                    f"Token id {int(tid)} has no valid transition from state {state}. "
                    "This row's generated continuation does not form a valid path "
                    "through the constraint automaton -- was this processor attached "
                    "from the first generated token?"
                )
            state = next_state
        return state

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if scores.shape[-1] != self.bridge.vocab_size:
            raise BackendError(
                f"scores width ({scores.shape[-1]}) does not match this processor's "
                f"vocab_size ({self.bridge.vocab_size}). This usually means vocab_size/model "
                "was not passed (or was wrong) at construction time -- pass `model=` so it can "
                "be read from model.config.vocab_size, which is the model's real logits width "
                "and can differ from len(tokenizer) (e.g. Qwen models pad their lm_head)."
            )
        batch_size = input_ids.shape[0]
        states = [
            self._state_for_row(input_ids[row, self.prompt_length:].tolist())
            for row in range(batch_size)
        ]
        # apply_batch (one gather + one masked_fill over the whole batch) is
        # measured to beat a per-row Python loop from batch_size=4 upward --
        # see scripts/benchmark_batched_gpu_mask.py. Real generate() calls
        # are batch_size>=1 per step, so this is the common case, not batch_size=1.
        return self.mask_cache.apply_batch(scores, states)
