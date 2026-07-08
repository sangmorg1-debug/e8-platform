"""
End-to-end Phase V integration test: a real transformers `model.generate()`
call, constrained via E8ConstrainedLogitsProcessor, verified to only ever
produce text that is a valid path through the compiled Constraint IR.

Uses hf-internal-testing/tiny-random-gpt2 (untrained, random weights) --
this test is not about generation *quality*, it's about whether the
constraint mechanism actually holds under a real model.generate() loop
(KV caching, EOS handling, LogitsProcessorList wiring), which none of the
other tests exercise since they call the processor/bridge directly.
"""
import pytest
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.tokenizer_bridge import TokenizerBridge
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor


@pytest.fixture(scope="module")
def tiny_model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained("hf-internal-testing/tiny-random-gpt2")
    model = AutoModelForCausalLM.from_pretrained("hf-internal-testing/tiny-random-gpt2")
    model.eval()
    return model, tokenizer


def _assert_valid_path_through_dfa(ir, tokenizer, generated_token_ids):
    bridge = TokenizerBridge(ir, tokenizer)
    state = 0
    for tid in generated_token_ids:
        if tokenizer.eos_token_id is not None and tid == tokenizer.eos_token_id:
            break
        next_state = bridge.step(state, tid)
        assert next_state is not None, (
            f"Generated token {tid} ({tokenizer.decode([tid])!r}) has no valid "
            f"transition from state {state} -- the constraint was violated."
        )
        state = next_state
    return state, bridge


def test_generate_respects_regex_constraint(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    ir = RegexFrontend().parse("true|false")

    prompt = "Answer:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_length = input_ids.shape[1]

    processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, device="cpu")

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=8,
            do_sample=False,
            logits_processor=[processor],
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0, prompt_length:].tolist()
    assert len(generated) > 0
    state, bridge = _assert_valid_path_through_dfa(ir, tokenizer, generated)


def test_generate_respects_json_schema_boolean_constraint(tiny_model_and_tokenizer):
    import json

    model, tokenizer = tiny_model_and_tokenizer
    schema = {"type": "boolean"}
    ir = JSONSchemaFrontend().parse(json.dumps(schema))

    prompt = "Value:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_length = input_ids.shape[1]

    processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, device="cpu")

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=8,
            do_sample=False,
            logits_processor=[processor],
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0, prompt_length:].tolist()
    assert len(generated) > 0
    _assert_valid_path_through_dfa(ir, tokenizer, generated)


def test_generate_with_beam_search_respects_constraint(tiny_model_and_tokenizer):
    # E8ConstrainedLogitsProcessor's own module docstring justifies its design
    # (recompute DFA state from scratch from full input_ids every call,
    # rather than tracking incremental per-row state) specifically to stay
    # correct when transformers reorders/duplicates beams between steps.
    # That claim had never actually been exercised against a real
    # num_beams>1 generate() call before this test.
    model, tokenizer = tiny_model_and_tokenizer
    ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")

    prompt = "Phone:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_length = input_ids.shape[1]

    processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, model=model)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=15,
            do_sample=False,
            num_beams=4,
            num_return_sequences=4,
            logits_processor=[processor],
            pad_token_id=tokenizer.eos_token_id,
        )

    assert output.shape[0] == 4
    for row in range(output.shape[0]):
        generated = output[row, prompt_length:].tolist()
        _assert_valid_path_through_dfa(ir, tokenizer, generated)


def test_generate_with_batched_beam_search_respects_constraint(tiny_model_and_tokenizer):
    # Harder version of the beam-search test above: multiple independent
    # prompts (batch_size=3) each with their own beams (num_beams=3), so
    # transformers' internal beam reordering happens per-prompt-group, not
    # just within a single flattened batch. Every one of the resulting
    # batch_size * num_beams rows must still be a valid DFA path.
    model, tokenizer = tiny_model_and_tokenizer
    ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")

    prompt = "Phone:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.repeat(3, 1)
    prompt_length = input_ids.shape[1]

    processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, model=model)

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=15,
            do_sample=False,
            num_beams=3,
            num_return_sequences=3,
            logits_processor=[processor],
            pad_token_id=tokenizer.eos_token_id,
        )

    assert output.shape[0] == 9  # 3 prompts * 3 returned sequences each
    for row in range(output.shape[0]):
        generated = output[row, prompt_length:].tolist()
        _assert_valid_path_through_dfa(ir, tokenizer, generated)


def test_generate_with_sampling_respects_constraint(tiny_model_and_tokenizer):
    # Every other test/benchmark in this platform uses greedy decoding
    # (do_sample=False). Real usage of constrained generation commonly wants
    # sampling for diversity; this confirms masked-out (-inf) logits stay at
    # probability zero after the softmax + multinomial draw, not just under
    # greedy argmax. High temperature is used deliberately to stress-test
    # that even a very flattened distribution never samples a masked token.
    model, tokenizer = tiny_model_and_tokenizer
    ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")

    prompt = "Phone:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.repeat(4, 1)
    prompt_length = input_ids.shape[1]

    for seed in range(5):
        torch.manual_seed(seed)
        processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, model=model)
        with torch.no_grad():
            output = model.generate(
                input_ids,
                max_new_tokens=15,
                do_sample=True,
                temperature=2.0,
                top_p=0.95,
                logits_processor=[processor],
                pad_token_id=tokenizer.eos_token_id,
            )
        for row in range(output.shape[0]):
            generated = output[row, prompt_length:].tolist()
            _assert_valid_path_through_dfa(ir, tokenizer, generated)


def test_generate_reaches_an_accepting_state_when_eos_is_emitted(tiny_model_and_tokenizer):
    model, tokenizer = tiny_model_and_tokenizer
    ir = RegexFrontend().parse("true|false")

    prompt = "Answer:"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    prompt_length = input_ids.shape[1]

    processor = E8ConstrainedLogitsProcessor(ir, tokenizer, prompt_length=prompt_length, device="cpu")

    with torch.no_grad():
        output = model.generate(
            input_ids,
            max_new_tokens=8,
            do_sample=False,
            logits_processor=[processor],
            pad_token_id=tokenizer.eos_token_id,
        )

    generated = output[0, prompt_length:].tolist()
    eos_id = tokenizer.eos_token_id
    if eos_id in generated:
        pre_eos = generated[: generated.index(eos_id)]
        state, bridge = _assert_valid_path_through_dfa(ir, tokenizer, pre_eos)
        assert bridge.is_accepting(state), (
            "EOS was emitted but the DFA state reached is not accepting -- "
            "the processor allowed EOS from a non-accepting state."
        )
