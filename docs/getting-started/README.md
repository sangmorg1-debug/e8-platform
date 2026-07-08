# E8 Platform Getting Started Guide

Welcome to the **E8 Symbolic Constraint Compiler Platform**!

## Installation
E8 can be installed in developer mode:
```bash
pip install -e .
```
For running the test suite:
```bash
pip install -e .[test]
```
For real-tokenizer/LLM integration (Phase V — `e8_runtime.tokenizer_bridge`,
`e8_runtime.gpu_backend`, `e8_runtime.logits_processor`):
```bash
pip install -e .[tokenizer]
```

## Quick Start (CLI)
1.  **Compile a constraint IR to binary (.e8c)**:
    ```bash
    e8 compile e8-spec/corpus/json_boolean.ir.json boolean.e8c
    ```
2.  **Inspect compiled FSM metadata**:
    ```bash
    e8 inspect boolean.e8c
    ```
3.  **Statelessly verify a token list**:
    ```bash
    e8 verify boolean.e8c "116 114 117 101"
    ```
4.  **Visualize FSM transitions**:
    ```bash
    e8 visualize boolean.e8c --format mermaid
    ```

## Constrained LLM Generation (Phase V)

Beyond compiling and verifying FSMs offline, this platform can constrain a
real HuggingFace `transformers` model's `generate()` output to match a
schema — every generated token is guaranteed to be a valid continuation of
the compiled automaton. This example is verified working as written
(`tests/test_e8_logits_processor.py`,
`tests/test_e8_phase5_integration.py`):

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")  # any frontend works here
prompt = "Phone number:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids

# Passing `model=` lets the processor read the correct vocab_size and device
# off the model itself, rather than assuming len(tokenizer) or CUDA (both
# real bugs found by running this exact example against Qwen and a CPU model
# respectively — see e8_runtime/logits_processor.py's module docstring).
processor = E8ConstrainedLogitsProcessor(
    ir, tokenizer, prompt_length=input_ids.shape[1], model=model
)
output = model.generate(
    input_ids,
    max_new_tokens=20,
    do_sample=False,
    logits_processor=[processor],
    pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True))
# -> e.g. "(818) 622-9000" -- always matches the pattern, never anything else
```

This scales to real production tokenizers (verified against GPT-2 and
`Qwen/Qwen1.5-0.5B`'s actual 151,646-token vocabulary — see
`docs/E8_PLATFORM_ROADMAP.md`'s Phase V section and
`e8-bench/results/qwen_tokenizer_bridge_benchmark.json`) and to batched
generation, where `GPUTokenMaskCache.apply_batch` measurably outperforms
Outlines' constrained-decoding backends as batch size grows — see
`e8-bench/results/e8_vs_outlines_batched_benchmark.json`.
