"""
Tests for e8_runtime.gpu_backend.GPUTokenMaskCache -- the first tensor/GPU
execution path in this platform. Uses hf-internal-testing/tiny-random-gpt2
(1000-token vocab) so this stays fast as part of the regular suite;
tests/test_e8_phase5_integration.py exercises real-scale timing.
"""
import pytest
import torch
from transformers import AutoTokenizer

from e8_core.errors import BackendError
from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_runtime.gpu_backend import GPUTokenMaskCache


@pytest.fixture(scope="module")
def tiny_tokenizer():
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")


def _cpu_cache(tiny_tokenizer, pattern):
    ir = RegexFrontend().parse(pattern)
    bridge = TokenizerBridge(ir, tiny_tokenizer)
    return bridge, GPUTokenMaskCache(bridge, device="cpu")


def test_mask_matches_bridge_allowed_ids_exactly(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "true|false")
    for state in bridge.all_state_ids:
        allowed = set(bridge.get_allowed_token_ids(state))
        mask = cache.get_mask(state)
        allowed_from_mask = set(torch.nonzero(mask, as_tuple=True)[0].tolist())
        assert allowed_from_mask == allowed


def test_mask_shape_and_dtype(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a|b")
    mask = cache.get_mask(bridge.all_state_ids[0])
    assert mask.shape == (bridge.vocab_size,)
    assert mask.dtype == torch.bool


def test_apply_sets_disallowed_positions_to_neg_inf(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    state = bridge.all_state_ids[0]
    logits = torch.randn(bridge.vocab_size)
    masked = cache.apply(logits, state)

    allowed = set(bridge.get_allowed_token_ids(state))
    for tid in range(bridge.vocab_size):
        if tid in allowed:
            assert masked[tid].item() == logits[tid].item()
        else:
            assert masked[tid].item() == float("-inf")


def test_apply_does_not_mutate_input_logits(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    state = bridge.all_state_ids[0]
    logits = torch.randn(bridge.vocab_size)
    original = logits.clone()
    cache.apply(logits, state)
    assert torch.equal(logits, original)


def test_apply_inplace_mutates_input_logits(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    state = bridge.all_state_ids[0]
    logits = torch.randn(bridge.vocab_size)
    result = cache.apply_(logits, state)
    assert result is logits
    allowed = set(bridge.get_allowed_token_ids(state))
    for tid in range(bridge.vocab_size):
        if tid not in allowed:
            assert logits[tid].item() == float("-inf")


def test_invalid_state_raises_backend_error(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    with pytest.raises(BackendError):
        cache.get_mask(9999)
    with pytest.raises(BackendError):
        cache.apply(torch.randn(bridge.vocab_size), 9999)


def test_defaults_to_cuda_when_available(tiny_tokenizer):
    ir = RegexFrontend().parse("a")
    bridge = TokenizerBridge(ir, tiny_tokenizer)
    cache = GPUTokenMaskCache(bridge)
    expected_device = "cuda" if torch.cuda.is_available() else "cpu"
    assert cache.device == expected_device
    mask = cache.get_mask(bridge.all_state_ids[0])
    assert mask.device.type == expected_device


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available in this environment")
def test_apply_on_real_cuda_device(tiny_tokenizer):
    ir = RegexFrontend().parse("true|false")
    bridge = TokenizerBridge(ir, tiny_tokenizer)
    cache = GPUTokenMaskCache(bridge, device="cuda")
    state = bridge.all_state_ids[0]

    logits = torch.randn(bridge.vocab_size, device="cuda")
    masked = cache.apply(logits, state)
    assert masked.device.type == "cuda"

    allowed = set(bridge.get_allowed_token_ids(state))
    masked_cpu = masked.cpu()
    logits_cpu = logits.cpu()
    for tid in range(bridge.vocab_size):
        if tid in allowed:
            assert masked_cpu[tid].item() == logits_cpu[tid].item()
        else:
            assert masked_cpu[tid].item() == float("-inf")


def test_apply_batch_matches_per_row_apply(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "true|false")
    states = bridge.all_state_ids[:3] if len(bridge.all_state_ids) >= 3 else bridge.all_state_ids
    logits = torch.randn(len(states), bridge.vocab_size)

    batched = cache.apply_batch(logits, states)
    for row, state in enumerate(states):
        expected = cache.apply(logits[row], state)
        assert torch.equal(batched[row], expected)


def test_apply_batch_does_not_mutate_input(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a|b")
    states = [bridge.all_state_ids[0], bridge.all_state_ids[0]]
    logits = torch.randn(2, bridge.vocab_size)
    original = logits.clone()
    cache.apply_batch(logits, states)
    assert torch.equal(logits, original)


def test_apply_batch_inplace_mutates_input(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a|b")
    states = [bridge.all_state_ids[0], bridge.all_state_ids[0]]
    logits = torch.randn(2, bridge.vocab_size)
    result = cache.apply_batch_(logits, states)
    assert result is logits
    allowed = set(bridge.get_allowed_token_ids(states[0]))
    for row in range(2):
        for tid in range(bridge.vocab_size):
            if tid not in allowed:
                assert logits[row, tid].item() == float("-inf")


def test_apply_batch_mismatched_batch_size_raises(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    logits = torch.randn(3, bridge.vocab_size)
    with pytest.raises(BackendError):
        cache.apply_batch(logits, [bridge.all_state_ids[0]])


def test_apply_batch_invalid_state_raises_backend_error(tiny_tokenizer):
    bridge, cache = _cpu_cache(tiny_tokenizer, "a")
    logits = torch.randn(1, bridge.vocab_size)
    with pytest.raises(BackendError):
        cache.apply_batch(logits, [9999])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available in this environment")
def test_apply_batch_on_real_cuda_device(tiny_tokenizer):
    ir = RegexFrontend().parse("true|false")
    bridge = TokenizerBridge(ir, tiny_tokenizer)
    cache = GPUTokenMaskCache(bridge, device="cuda")
    states = bridge.all_state_ids[:3] if len(bridge.all_state_ids) >= 3 else bridge.all_state_ids
    logits = torch.randn(len(states), bridge.vocab_size, device="cuda")

    batched = cache.apply_batch(logits, states)
    assert batched.device.type == "cuda"
    for row, state in enumerate(states):
        allowed = set(bridge.get_allowed_token_ids(state))
        row_cpu = batched[row].cpu()
        logits_cpu = logits[row].cpu()
        for tid in range(bridge.vocab_size):
            if tid in allowed:
                assert row_cpu[tid].item() == logits_cpu[tid].item()
            else:
                assert row_cpu[tid].item() == float("-inf")
