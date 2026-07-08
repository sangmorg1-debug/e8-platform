"""
Tests for e8_runtime.logits_processor.E8ConstrainedLogitsProcessor, exercised
directly against the transformers LogitsProcessor.__call__(input_ids, scores)
contract (not via a full model.generate() loop -- see
tests/test_e8_phase5_integration.py for that end-to-end case).
"""
import pytest
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from e8_core.errors import BackendError
from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor


@pytest.fixture(scope="module")
def tiny_tokenizer():
    return AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")


@pytest.fixture(scope="module")
def tiny_model():
    model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-gpt2")
    model.eval()
    return model


def _make_processor(tiny_tokenizer, pattern, prompt_length=3):
    ir = RegexFrontend().parse(pattern)
    return E8ConstrainedLogitsProcessor(ir, tiny_tokenizer, prompt_length=prompt_length, device="cpu")


def test_masks_disallowed_tokens_to_neg_inf(tiny_tokenizer):
    processor = _make_processor(tiny_tokenizer, "a", prompt_length=3)
    input_ids = torch.tensor([[1, 2, 3]])  # prompt only, no generated tokens yet
    scores = torch.randn(1, processor.bridge.vocab_size)

    out = processor(input_ids, scores)

    allowed = set(processor.bridge.get_allowed_token_ids(0))
    for tid in range(processor.bridge.vocab_size):
        if tid not in allowed:
            assert out[0, tid].item() == float("-inf")


def test_replays_generated_tokens_to_find_current_state(tiny_tokenizer):
    processor = _make_processor(tiny_tokenizer, "true|false", prompt_length=2)
    generated = tiny_tokenizer.encode("tru", add_special_tokens=False)
    input_ids = torch.tensor([[10, 11] + generated])
    scores = torch.randn(1, processor.bridge.vocab_size)

    expected_state = 0
    for tid in generated:
        expected_state = processor.bridge.step(expected_state, tid)
    assert expected_state is not None

    out = processor(input_ids, scores)
    expected_allowed = set(processor.bridge.get_allowed_token_ids(expected_state))
    for tid in range(processor.bridge.vocab_size):
        if tid not in expected_allowed:
            assert out[0, tid].item() == float("-inf")


def test_batch_rows_are_independent(tiny_tokenizer):
    processor = _make_processor(tiny_tokenizer, "a|b", prompt_length=1)
    input_ids = torch.tensor([[0], [0]])
    scores = torch.randn(2, processor.bridge.vocab_size)

    out = processor(input_ids, scores)
    allowed = set(processor.bridge.get_allowed_token_ids(0))
    for row in range(2):
        for tid in range(processor.bridge.vocab_size):
            if tid not in allowed:
                assert out[row, tid].item() == float("-inf")


def test_off_schema_continuation_raises_backend_error(tiny_tokenizer):
    processor = _make_processor(tiny_tokenizer, "a", prompt_length=1)
    # Find a real token id whose decoded text does not start with "a" --
    # replaying it from state 0 has no valid transition.
    bad_token = None
    for tid in range(tiny_tokenizer.vocab_size):
        text = tiny_tokenizer.decode([tid])
        if text and text[0] != "a":
            bad_token = tid
            break
    assert bad_token is not None

    input_ids = torch.tensor([[0, bad_token]])
    scores = torch.randn(1, processor.bridge.vocab_size)

    with pytest.raises(BackendError):
        processor(input_ids, scores)


class _FakeConfig:
    def __init__(self, vocab_size):
        self.vocab_size = vocab_size


class _FakeModel:
    def __init__(self, vocab_size):
        self.config = _FakeConfig(vocab_size)


def test_model_vocab_size_can_exceed_tokenizer_length(tiny_tokenizer):
    # Regression test for a real bug found benchmarking against Qwen1.5-0.5B:
    # len(tokenizer) is 151646 but model.config.vocab_size (the model's real
    # logits width, lm_head padded for hardware efficiency) is 151936.
    # Reproduce the same shape relationship at tiny scale: pretend the model's
    # logits are wider than len(tiny_tokenizer).
    padded_vocab_size = len(tiny_tokenizer) + 50
    ir = RegexFrontend().parse("a")
    processor = E8ConstrainedLogitsProcessor(
        ir, tiny_tokenizer, prompt_length=1, device="cpu", model=_FakeModel(padded_vocab_size)
    )
    assert processor.bridge.vocab_size == padded_vocab_size

    input_ids = torch.tensor([[0]])
    scores = torch.randn(1, padded_vocab_size)
    out = processor(input_ids, scores)
    assert out.shape[-1] == padded_vocab_size
    # The padding tokens (beyond the real tokenizer vocabulary) must never be allowed.
    allowed = set(processor.bridge.get_allowed_token_ids(0))
    for tid in range(len(tiny_tokenizer), padded_vocab_size):
        assert tid not in allowed
        assert out[0, tid].item() == float("-inf")


def test_vocab_size_mismatch_raises_clear_backend_error(tiny_tokenizer):
    processor = _make_processor(tiny_tokenizer, "a", prompt_length=1)
    input_ids = torch.tensor([[0]])
    wrong_width_scores = torch.randn(1, processor.bridge.vocab_size + 10)
    with pytest.raises(BackendError):
        processor(input_ids, wrong_width_scores)


def test_device_is_auto_detected_from_model_not_assumed_cuda(tiny_tokenizer, tiny_model):
    # Regression test for a real bug found running the getting-started
    # example verbatim: a model left on CPU (the default -- .to("cuda") is
    # opt-in) combined with GPUTokenMaskCache's "default to CUDA if
    # available" behavior produced a device-mismatch RuntimeError. Passing
    # `model` (with no explicit `device=`) must read the real device off the
    # model's own parameters instead of assuming CUDA.
    assert next(tiny_model.parameters()).device.type == "cpu"
    ir = RegexFrontend().parse("a")
    processor = E8ConstrainedLogitsProcessor(ir, tiny_tokenizer, prompt_length=1, model=tiny_model)
    assert processor.mask_cache.device == "cpu"

    input_ids = torch.tensor([[0]])
    scores = torch.randn(1, processor.bridge.vocab_size)
    out = processor(input_ids, scores)  # must not raise a device-mismatch error
    assert out.device.type == "cpu"


def test_full_generate_call_works_with_model_on_cpu_and_no_explicit_device(tiny_tokenizer, tiny_model):
    # End-to-end version of the bug above: model.generate() with a
    # processor built from `model=` only (no explicit device=) must not
    # crash, on a model that was never moved off CPU.
    ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")
    prompt = "Phone:"
    input_ids = tiny_tokenizer(prompt, return_tensors="pt").input_ids
    processor = E8ConstrainedLogitsProcessor(
        ir, tiny_tokenizer, prompt_length=input_ids.shape[1], model=tiny_model
    )
    with torch.no_grad():
        output = tiny_model.generate(
            input_ids,
            max_new_tokens=10,
            do_sample=False,
            logits_processor=[processor],
            pad_token_id=tiny_tokenizer.eos_token_id,
        )
    assert output.shape[1] > input_ids.shape[1]
