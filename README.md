<div align="center">

# E8

**A compiler for schemas, regex, and grammars that guarantees an LLM's output matches them — verified during generation, not repaired after it.**

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)
[![Tests: 210 passing](https://img.shields.io/badge/tests-210%20passing-brightgreen.svg)](tests/)
[![Status: pre-1.0](https://img.shields.io/badge/status-pre--1.0-orange.svg)](docs/E8_PLATFORM_ROADMAP.md)

</div>

---

E8 compiles a JSON Schema, an XML Schema, an OpenAPI operation, an EBNF
grammar, a SQL `SELECT` shape, a GraphQL selection set, or a regex into one
shared **Constraint IR** — the same intermediate representation regardless
of which frontend produced it. That IR is optimized, packaged into a
portable `.e8c` binary artifact, and run through verification/execution
backends including a real `transformers.LogitsProcessor` that constrains
token-by-token generation so the model's output is *never* invalid, rather
than validated and retried after the fact.

**This is a young, honestly-scored project, not an established one.**
Every number below has a script or a test behind it in this repo — see
[`docs/compatibility.md`](docs/compatibility.md)'s Verified Status Log for
the full record, including the bugs found and the claims that didn't hold up.

## Contents

- [Why E8](#why-e8)
- [Quickstart](#quickstart)
- [Constraining a real model](#constraining-a-real-model)
- [Benchmarks](#benchmarks)
- [Architecture](#architecture)
- [Related work](#related-work)
- [Status &amp; honesty log](#status--honesty-log)
- [Contributing](#contributing)

## Why E8

Most structured-generation tools are a single runtime library bolted onto
one grammar format, usually JSON. E8 is shaped differently:

- **Seven frontends, one IR.** `regex`, `json_schema`, `xml_schema`,
  `openapi`, `ebnf` (a real lexer/parser/AST, not a regex-composition
  wrapper), `sql`, and `graphql` all compile to the same
  `ConstraintIR` — nobody else in this space ships SQL or GraphQL frontends.
- **A portable, offline-verifiable artifact.** `.e8c` is a versioned binary
  format you can inspect, hash-check, and verify *before* a model ever
  runs — not just a runtime object that exists for the duration of one
  process.
- **An actual verification story**, not just a runtime: an independent
  reference oracle (`ReferenceRuntime`), an exhaustive backend-equivalence
  matrix across five implementations, IR-level mutation testing, and a
  frozen conformance corpus that rejects silent regeneration.
- **Real constrained decoding**, not a toy: verified correct under greedy
  decoding, beam search, and sampling against real HuggingFace models, at
  real vocabulary scale (GPT-2 and Qwen1.5-0.5B's actual 151,646-token
  vocabulary).

## Quickstart

```bash
pip install -e .
e8 compile e8-spec/corpus/json_boolean.ir.json boolean.e8c
e8 inspect boolean.e8c
e8 verify boolean.e8c "116 114 117 101"
e8 visualize boolean.e8c --format mermaid
```

## Constraining a real model

```bash
pip install -e ".[tokenizer]"
```

```python
from transformers import AutoTokenizer, AutoModelForCausalLM
from e8_frontends.regex_frontend import RegexFrontend
from e8_runtime.logits_processor import E8ConstrainedLogitsProcessor

tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")

ir = RegexFrontend().parse(r"\(\d\d\d\) \d\d\d-\d\d\d\d")
prompt = "Phone number:"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids

processor = E8ConstrainedLogitsProcessor(
    ir, tokenizer, prompt_length=input_ids.shape[1], model=model
)
output = model.generate(
    input_ids, max_new_tokens=20, do_sample=False,
    logits_processor=[processor], pad_token_id=tokenizer.eos_token_id,
)
print(tokenizer.decode(output[0, input_ids.shape[1]:], skip_special_tokens=True))
# -> "(818) 622-9000" -- always matches the pattern, never anything else
```

Full guide, including the tokenizer-bridge and GPU-masking layers this
builds on: [`docs/getting-started/README.md`](docs/getting-started/README.md).

## Benchmarks

Measured on this machine (GTX 1660 Ti) against `Qwen/Qwen1.5-0.5B`, same
prompt and pattern, no vocabulary quantization or model compression
involved anywhere — see
[`e8-bench/results/`](e8-bench/results/) for the raw JSON and
[`scripts/benchmark_e8_vs_xgrammar_batched.py`](scripts/benchmark_e8_vs_xgrammar_batched.py)
to reproduce, including against [XGrammar](https://github.com/mlc-ai/xgrammar) —
the default structured-generation backend in vLLM, SGLang, and
TensorRT-LLM as of early 2026.

| Batch size | E8 | XGrammar | Outlines (`outlines_core`) | Outlines (`llguidance`) | Unconstrained baseline |
|---:|---:|---:|---:|---:|---:|
| 1  | 27.7 tok/s  | 28.3 tok/s  | 27.7 tok/s  | 27.7 tok/s  | 21.3 tok/s  |
| 4  | 112.2 tok/s | 108.1 tok/s | 108.4 tok/s | 107.3 tok/s | 85.8 tok/s  |
| 16 | 417.1 tok/s | 407.2 tok/s | 382.0 tok/s | 343.5 tok/s | 306.4 tok/s |
| 32 | 481.4 tok/s | 473.1 tok/s | 430.0 tok/s | 364.3 tok/s | 370.3 tok/s |

**E8 is competitive with XGrammar end-to-end, not behind it**: XGrammar
edges ahead by ~2% at batch=1, E8 edges ahead by ~2-4% at batch=4/16/32.
All four constrained systems land within roughly 10% of each other at
every batch size, and all four produced schema-valid output 100% of the
time; the unconstrained baseline never matched. This doesn't contradict
XGrammar's own sub-40µs *mask-computation-time* claim — that figure
describes the isolated mask-application step, not full `model.generate()`
throughput, which at this model/batch scale is dominated by the
transformer forward pass itself. Whether XGrammar's architectural
advantage widens at larger vocabularies, longer contexts, or bigger models
is untested here and not claimed either way. VRAM footprint is not
meaningfully different between any of the systems measured (within a
~16MB band on a ~906MB model at batch=16) — see
`e8-bench/results/vram_usage_benchmark.json`.

## Architecture

```text
Frontend                Compiler                  Artifact       Runtime
--------                --------                  --------       -------
regex                                                             VerificationBackend
JSON Schema     -->   Constraint IR  -->  PassManager  -->  .e8c  ExecutionBackend
XML Schema             (states/           (validation/                StreamingRuntime
OpenAPI                 transitions/        reachability/               ReferenceRuntime
EBNF                    masks)              minimize/                        |
SQL                                          canonicalize)                   v
GraphQL                                                                  C ABI
                                                                              |
                                                                              v
                                              TokenizerBridge -> GPUTokenMaskCache
                                                      -> E8ConstrainedLogitsProcessor
                                                      -> real model.generate()
```

| Path | What it is |
|---|---|
| `e8_core/` | Constraint IR, `PassManager` optimization passes (including real Moore's-algorithm DFA minimization), `.e8c` artifact format |
| `e8_runtime/` | Verification/execution backends, streaming, tokenizer bridge, GPU masking, `LogitsProcessor` |
| `e8_frontends/` | regex, JSON Schema, XML Schema, OpenAPI, EBNF, SQL, GraphQL frontends |
| `e8_cli/` | The `e8` command-line tool |
| `e8_backends/` | Export targets (C++/Rust/TypeScript) |
| `e8-spec/` | Normative specs, ADRs, machine-readable capability flags |
| `e8-bench/` | Frozen conformance corpora, golden artifacts, benchmark results |
| `docs/` | Roadmap, validation plan, verified status log, threat model, SDK/getting-started guides |
| `tests/` | Test suite (`test_e8_*.py`) |

## Related work

- [`research/`](research/) in this same repo is a **separate, unrelated
  project** (`neuro_symbolic`: BitLinear/ternary quantization, E8-lattice
  weight quantization, and adapter training experiments on consumer GPUs).
  It does not gate this platform and this platform does not depend on it —
  see [`CONTRIBUTING.md`](CONTRIBUTING.md). One finding worth flagging
  explicitly: an ablation in that project found E8-lattice quantization
  underperforms plain per-dimension scalar quantization for compressing a
  real pretrained model's embedding table — see
  [`research/docs/e8_lattice_vocabulary_quantization_ablation_2026-07-08.md`](research/docs/e8_lattice_vocabulary_quantization_ablation_2026-07-08.md).
  That finding is about embedding-table compression specifically and says
  nothing about this platform's constrained-decoding results above.
- [**LatticeMemory**](https://github.com/sangmorg1-debug/latticememory) —
  a separate project by the same author applying E8-lattice-snapped
  embeddings to semantic caching (32× compression, O(1) hits on
  repeat/paraphrase queries). Different application (embedding compression
  for retrieval, not schema-constrained decoding) and a different codebase;
  linked here as related work, not independently verified by this repo.

## Status & honesty log

See [`docs/E8_PLATFORM_ROADMAP.md`](docs/E8_PLATFORM_ROADMAP.md) for the
living phase-by-phase status and [`docs/compatibility.md`](docs/compatibility.md)
for the Verified Status Log. Nothing in either document is marked done
without a passing test or a reproducible script backing it — including the
bugs found along the way (a vocab-size/device mismatch that crashed on
real models, a "starvation state" that failed silently and one step late,
an order-dependent import bug from an internal reorg) and the claims that
didn't survive contact with a real benchmark (a VRAM-efficiency claim that
reversed on reproduction; see the roadmap for what that refers to).

## Contributing

See [`CONTRIBUTING.md`](CONTRIBUTING.md) for the RFC/ADR process and code
standards, including the rule that production modules must not depend on
`research/` or `tests/`.

## License

[MIT](LICENSE).
