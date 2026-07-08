"""
Tests for e8_runtime.tokenizer_bridge -- the first genuine tokenizer
integration in this platform. Uses hf-internal-testing/tiny-random-gpt2
(1000-token vocab) so precomputation stays fast (~5ms) as part of the
regular test suite; tests/test_e8_phase5_integration.py exercises this
against real production tokenizers (GPT-2, Qwen) with real measured timing.
"""
import pytest
from transformers import AutoTokenizer

from e8_core.errors import BackendError
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge, TokenizedExecutionBackend


@pytest.fixture(scope="module")
def tiny_tokenizer():
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")


def test_bridge_validates_real_multi_token_word(tiny_tokenizer):
    ir = RegexFrontend().parse("true|false")
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    backend.load(ir)

    tokens = tiny_tokenizer.encode("true", add_special_tokens=False)
    assert len(tokens) >= 1
    for tok_id in tokens:
        assert backend.step(tok_id) is True
    assert backend.is_accepted() is True


def test_bridge_rejects_invalid_continuation(tiny_tokenizer):
    ir = RegexFrontend().parse("abc")
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    backend.load(ir)

    # Find a real vocab token whose decoded text starts with something
    # other than "a" -- must be rejected as the first step.
    rejected = False
    for tid in range(tiny_tokenizer.vocab_size):
        text = tiny_tokenizer.decode([tid])
        if text and text[0] not in ("a",):
            rejected = not backend.step(tid)
            break
    assert rejected is True


def test_get_allowed_token_ids_returns_real_vocab_ids_and_they_decode_consistently(tiny_tokenizer):
    ir = RegexFrontend().parse("a|b")
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    backend.load(ir)

    allowed = backend.get_allowed_token_ids()
    assert len(allowed) > 0
    for tid in allowed:
        text = tiny_tokenizer.decode([tid])
        assert text[0] in ("a", "b")


def test_eos_allowed_only_at_accepting_state(tiny_tokenizer):
    ir = RegexFrontend().parse("a")  # single-char pattern: state 0 -> state (accepting) on 'a'
    bridge = TokenizerBridge(ir, tiny_tokenizer)

    eos_id = tiny_tokenizer.eos_token_id
    assert eos_id is not None

    non_accepting_states = [s for s in bridge.all_state_ids if not bridge.is_accepting(s)]
    accepting_states = [s for s in bridge.all_state_ids if bridge.is_accepting(s)]
    assert non_accepting_states and accepting_states

    for s in non_accepting_states:
        assert eos_id not in bridge.get_allowed_token_ids(s)
    for s in accepting_states:
        assert eos_id in bridge.get_allowed_token_ids(s)


def test_reset_clears_state_and_history(tiny_tokenizer):
    ir = RegexFrontend().parse("true|false")
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    backend.load(ir)

    tokens = tiny_tokenizer.encode("true", add_special_tokens=False)
    for t in tokens:
        backend.step(t)
    assert backend.current_state != 0

    backend.reset()
    assert backend.current_state == 0
    assert backend.history == []


def test_bridge_raises_backend_error_for_invalid_state(tiny_tokenizer):
    ir = RegexFrontend().parse("a")
    bridge = TokenizerBridge(ir, tiny_tokenizer)
    with pytest.raises(BackendError):
        bridge.get_allowed_token_ids(9999)


def test_unloaded_backend_raises_backend_error(tiny_tokenizer):
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    with pytest.raises(BackendError):
        backend.get_allowed_token_ids()
    with pytest.raises(BackendError):
        backend.step(0)


def test_starved_state_raises_clear_backend_error_at_construction(tiny_tokenizer):
    # Regression test for a real bug: the tiny tokenizer's trimmed 1000-token
    # vocabulary has no single token, of any length, that decodes to text
    # starting with "{" -- so state 0 of this pattern's automaton has ZERO
    # valid real-vocabulary continuations (a "starvation state"). Before this
    # check existed, this failed silently at generation time: greedy argmax
    # over an all -inf row still returns an index, and the actual failure
    # only surfaced one step later inside E8ConstrainedLogitsProcessor with a
    # misleading "was this processor attached from the first generated
    # token?" message that blamed the wrong thing. This must now fail
    # immediately at TokenizerBridge construction, with the real cause.
    ir = RegexFrontend().parse("{")
    with pytest.raises(BackendError, match="zero valid token continuations"):
        TokenizerBridge(ir, tiny_tokenizer)


def test_bridge_works_with_json_schema_frontend(tiny_tokenizer):
    import json
    schema = {"type": "boolean"}
    ir = JSONSchemaFrontend().parse(json.dumps(schema))
    backend = TokenizedExecutionBackend(tiny_tokenizer)
    backend.load(ir)

    for text in ["true", "false"]:
        backend.reset()
        tokens = tiny_tokenizer.encode(text, add_special_tokens=False)
        for t in tokens:
            assert backend.step(t) is True
        assert backend.is_accepted() is True
