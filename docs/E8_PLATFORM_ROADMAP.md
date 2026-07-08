# E8 Compiler & Runtime Platform — Roadmap

This synthesizes the most advanced plan discussed across the Gemini/Antigravity
planning sessions for this project (external documents, not stored in this
repo) with what has actually been built and verified in-repo
(`e8_core`/`e8_runtime`/`e8_frontends`/`e8_cli`/`e8-spec`/`e8-bench`) as of
this audit. A linked ChatGPT conversation was cited as a source but could not
be fetched (client-rendered page, not accessible to automated tools) — this
roadmap is built from pasted excerpts instead, cross-checked against the
codebase rather than taken at face value.

**Ground rule for this document, carried over from the audit that produced
it:** every phase below is tagged with its actual status. Nothing is marked
done unless it has a passing test or a reproducible script backing it.

---

## Status legend

- ✅ **Verified** — built and independently tested in this repo this session.
- 🟡 **Partial** — some real infrastructure exists; scope is narrower than what was discussed.
- ⚠️ **Claimed, unverified** — asserted in planning documents or a different module; not reproduced against this platform.
- ⬜ **Not started**

---

## Track A: Compiler Platform (`e8_core` / `e8_runtime` / `e8_frontends` / `e8_cli`)

This is the real, in-repo system: regex/JSON-Schema → Constraint IR →
optimization passes → `.e8c` binary artifact → verification/execution
backends → C ABI → real tokenizer/LLM integration (Phase V). 186/186 `e8_*`
tests pass as of this update (350/350 across the whole repo, including the
separate `neuro_symbolic` project's tests).

### Phase III (current) — Validation Foundation

| Item | Status | Evidence |
|---|---|---|
| Specification traceability matrix (IR-001/002/003, E8C-014, DET-001/002/003, BE-001 → code → test) | ✅ | `docs/spec_traceability.md`, `tests/test_e8_traceability.py` |
| Reference oracle (`ReferenceRuntime`) | ✅ | `e8_runtime/reference.py` |
| Exhaustive backend equivalence matrix | ✅ | `tests/test_e8_backend_equivalence.py` (BE-001) — 5 real backends (ReferenceRuntime, ExecutionBackend, VerificationBackend, `StreamingRuntime` (new), C ABI incl. new `e8_current_state`) × Accept/Reject, Final State, Allowed Mask. `DecoderRuntime`/`VerificationRuntime` from planning docs were not built as separate classes; their roles are filled by `ExecutionBackend`/`VerificationBackend`. |
| `StreamingRuntime` | ✅ | `e8_runtime/streaming.py` — genuinely new capability (dead-end detection mid-stream), not a rename. `tests/test_e8_streaming.py`. |
| Typed error hierarchy | ✅ | `e8_core/errors.py`, `tests/test_e8_errors.py`. Extended to cover out-of-range numeric IDs (`struct.error` used to leak raw from `ArtifactBuilder.build_binary`; now a clean `ValidationError` from `IRValidator`). |
| Corrupted/malformed-artifact rejection | ✅ | `tests/test_e8_regressions.py` + `tests/test_e8_malformed_artifacts.py` (11 cases: invalid/duplicate/missing state IDs, out-of-range uint32/uint16 fields, unreachable accept states across profiles, well-formed-but-unsupported layout versions, malformed-but-parseable metadata shapes). |
| Mutation testing | 🟡 | `e8_cli/mutation_tester.py` — real, IR-level mutation testing (not source-code mutation). Measured scores 65–92% across the corpus, honestly below the ≥95% target named in planning docs; not a 1.0 release blocker per `docs/E8_VALIDATION_PLAN.md`. |
| End-to-end pipeline fuzzing | ✅ | `e8_cli/pipeline_fuzzer.py` / `e8 fuzz-pipeline` — 0 failures across 1,100+ random patterns. "Isomorphic round-trip" is a data-level check (exported text matches IR), not an external compiler invocation. |
| Determinism (binary/IR/semantic split) | ✅/🟡 | `tests/test_e8_determinism.py` — DET-001 (binary, hash-seed independence), DET-002 (IR), DET-003 (semantic, across all profiles) all real and passing on this one Windows machine. Cross-platform (Windows/Linux/macOS) byte-identity remains **unverified**, explicitly marked out of scope for 1.0 in `docs/E8_VALIDATION_PLAN.md` rather than silently assumed. |
| Golden artifact regression | ✅ | `e8-bench/golden/json_boolean.e8c`. |
| Corpus evolution policy | ✅ | `e8-bench/corpus/Corpus-0001/0002/0003/`, `scripts/corpus_conformance.py`, `tests/test_e8_corpus.py`. Previously prose-only in `RELEASE.md` with zero backing files. Frozen corpora reject regeneration (verified). |
| DFA minimization (`speed`/`tiny`/`memory` profiles) | ✅ | `e8_core/pass_manager.py`'s `MinimizationPass` — real Moore's-algorithm partition refinement, closing a gap this doc flagged repeatedly ("no DFA/Hopcroft minimization... pass yet"). Measured real reductions: `true\|false` 10→8 states, `a(b\|c)*d` 5→3 states; already-minimal patterns are a correct no-op. 10 dedicated tests (`tests/test_e8_minimization.py`) verify accept/reject equivalence (exhaustive over up to 2000 probe strings/pattern), determinism, and the start-state-ID-0 invariant — plus the existing `test_semantic_determinism_across_profiles` (DET-003), whose docstring explicitly anticipated exactly this change. `balanced`/`deterministic` deliberately excluded: both are what `e8-bench`'s frozen corpora and golden artifact are compiled/hash-checked against, and changing their output isn't a decision to make as a side effect of an unrelated optimization pass. |
| Normative plan vs. dated report split | ✅ | `docs/E8_VALIDATION_PLAN.md` (normative, no dated numbers) + `docs/validation_reports/validation_report_2026-07-07.md` (this session's actual evidence). |

### Phase III.5 — status: complete

All five items originally listed here (exhaustive backend matrix, semantic/binary determinism split, malformed-artifact corpus, corpus evolution policy, plan/report split) are done — see the table above and `docs/validation_reports/validation_report_2026-07-07.md` for the run that verifies it. Two real bugs were found and fixed along the way that weren't anticipated by the original gap list: a raw `struct.error` leaking out of `ArtifactBuilder.build_binary` for out-of-range numeric IDs, and the corresponding missing `IRValidator` bounds checks.

### Phase IV — Frontend breadth

| Item | Status | Evidence |
|---|---|---|
| XML Schema frontend | ✅ | `e8_frontends/xml_schema_frontend.py` — same regex-composition strategy as `JSONSchemaFrontend`. Supports nested elements, attributes, and `string`/`integer`/`number`/`boolean` leaf types; raises `FrontendError` (not silent miscompilation) for unsupported element types, unsupported attribute types, and missing element names. Wired into `e8 compile` (`.xsd` extension), the backend equivalence matrix, and a new frozen `Corpus-0004`. 9 unit tests (`tests/test_e8_xml_schema_frontend.py`) + 1 CLI test. |
| OpenAPI frontend | ✅ | `e8_frontends/openapi_frontend.py` — a document-navigation layer (paths → method → requestBody/responses → `application/json` content → schema), not a new compiler: the extracted schema is handed to `JSONSchemaFrontend` unchanged. Raises `FrontendError` for unknown path/method/status, missing requestBody, non-JSON content types, and `$ref` (not resolved — schemas must be inlined). Wired into `e8 compile` (`.openapi` extension + `--openapi-path`/`--openapi-method`/`--openapi-status`/`--openapi-request-body` flags), the backend equivalence matrix, and a new frozen `Corpus-0005`. 10 unit tests + 2 CLI tests. |
| EBNF frontend | ✅ | `e8_frontends/ebnf_frontend.py` — a genuine grammar compiler, not a regex-composition wrapper: a real lexer/recursive-descent parser builds an AST (literal/ref/concat/alt/opt/rep), non-terminal references are resolved by inline expansion, and the result is built directly into an NFA using `RegexFrontend`'s own Thompson-construction primitives (`NFA.from_literal`/`concatenate`/`alternate`/`kleene_star`), then `RegexFrontend.nfa_to_ir()` (newly factored out for this reuse) does subset construction. Rejects direct and indirect recursive rule references (this compiler only builds finite automata) and undefined rule references with `FrontendError`, not a hang or silent wrong answer. Wired into `e8 compile` (`.ebnf` extension + `--ebnf-start-rule`), the backend equivalence matrix, and a new frozen `Corpus-0006`. 18 unit tests + 1 CLI test. |
| SQL frontend | ✅ | `e8_frontends/sql_frontend.py` — regex-composition (`SELECT (* \| col1, col2, ...) FROM table [WHERE col = value]`) from a table/columns schema. Documented scope: the SELECT list is `*` or the *entire* declared column list in order (no arbitrary subsets/permutations); one optional `WHERE col = value` equality clause only (no AND/OR/JOIN/ORDER BY). Raises `FrontendError` for missing table/columns and malformed input. Wired into `e8 compile` (`.sql` extension), the backend equivalence matrix, and a new frozen `Corpus-0007`. 10 unit tests + 1 CLI test. |
| GraphQL frontend | ✅ | `e8_frontends/graphql_frontend.py` — regex-composition compiling a query **selection set** (`{ field1 field2 nested { subField } }`) from a fields schema, *not* a full GraphQL SDL document (no `type`/`interface`/`union`/`enum` declarations, no directives, no arguments/fragments/variables — a genuinely different, harder problem intentionally not attempted). Same "all fields required, in order" scope limit as JSON/XML Schema. Wired into `e8 compile` (`.graphql` extension), the backend equivalence matrix, and a new frozen `Corpus-0008`. 9 unit tests + 1 CLI test. |

Known scope limits carried over from `JSONSchemaFrontend`, same as before: no optional elements/attributes (`minOccurs`/`maxOccurs`), no repeated elements, no mixed content, no namespaces, no attribute enumerations. Every declared child is required, in declaration order. **Phase IV is now complete** — all six planned frontends (XML Schema, OpenAPI, EBNF, SQL, GraphQL, plus the original regex/JSON Schema) exist, tested, wired into the CLI, the backend equivalence matrix, and frozen corpora (`Corpus-0001` through `Corpus-0008`).

### Phase V — The actual missing bridge: real LLM integration — status: complete (Transformers only)

This was the single biggest gap between what's discussed and what existed
before this phase. Items 1–3 and the E8-vs-Outlines-vs-LLGuidance benchmark
reproduction are now built, tested, and verified end-to-end against a real
`transformers` model; only "other serving engines" (vLLM/llama.cpp/SGLang/
MLX) remains unstarted.

| Item | Status | Evidence |
|---|---|---|
| Tokenizer integration | ✅ | `e8_runtime/tokenizer_bridge.py` — `TokenizerBridge` precomputes, per DFA state, which real vocabulary tokens are valid continuations by decoding and walking every token through the character-level automaton (`decode-and-walk`, not a heuristic). Verified against `hf-internal-testing/tiny-random-gpt2` (1000 tokens), full `gpt2` (50257 tokens), and now `Qwen/Qwen1.5-0.5B` (151646 tokens, the actual target model): correctly handles multi-token words, partial-prefix tokens, and EOS-only-from-accepting-state. **Real measured Qwen-scale precompute cost** (`scripts/benchmark_qwen_tokenizer_bridge.py`, `e8-bench/results/qwen_tokenizer_bridge_benchmark.json`): 0.97s for a 10-state regex pattern, 2.31s for a 39-state JSON schema (`{name: string, active: boolean}`) — scales roughly linearly with vocab size (consistent with the 50k-vocab measurement) and sub-linearly with state count. This is a one-time load-time cost, not a per-generation-step cost; per-lookup cost after precompute stays O(1) at ~0.3-0.4us regardless of scale. Not yet measured for automata with hundreds+ of states, where this cost would grow further. 8 unit tests (`tests/test_e8_tokenizer_bridge.py`, using the fast tiny tokenizer; the Qwen-scale script is deliberately not part of the pytest suite since it's too slow to run on every invocation). |
| GPU-backed mask application | ✅ | `e8_runtime/gpu_backend.py` — `GPUTokenMaskCache` turns each state's allowed-token-id list into a dense `torch.BoolTensor` mask; `apply()`/`apply_()` do single-row logits masking as one tensor op. 14 unit tests (`tests/test_e8_gpu_backend.py`) including real-CUDA tests on this machine's GTX 1660 Ti. **Honest single-row benchmark** (`scripts/benchmark_gpu_mask.py`, `e8-bench/results/gpu_mask_benchmark.json`, GPT-2/50257-vocab): pure-Python list-scan masking is ~7.05ms/call; CPU tensor masking is ~0.104ms/call (68× faster); single-call CUDA tensor masking is ~0.426ms/call — *slower* than the CPU tensor path, because kernel-launch/synchronize overhead dominates an unbatched op that small. |
| Batched GPU mask application | ✅ | `GPUTokenMaskCache.apply_batch()`/`apply_batch_()` — stacks all states' masks into one `[num_states, vocab_size]` tensor at load time and gathers a whole batch's masks with a single `index_select` + one `masked_fill_`, no per-row Python loop. **Honest batch-size sweep** (`scripts/benchmark_batched_gpu_mask.py`, `e8-bench/results/batched_gpu_mask_benchmark.json`, GPT-2/50257-vocab, GTX 1660 Ti): CPU still wins at batch_size=1 (0.140ms vs. 0.658ms CUDA), but CUDA overtakes CPU by batch_size=4 (0.163ms vs. 0.447ms) and the gap widens to 10.9× at batch_size=16 (0.181ms vs. 1.97ms) and 18.2× at batch_size=64 (0.445ms vs. 8.09ms). This confirms the theory from the single-row benchmark: GPU masking only pays off once launch overhead is amortized across a batch, and it does pay off clearly at realistic multi-sequence serving batch sizes. |
| Transformers `LogitsProcessor` integration | ✅ | `e8_runtime/logits_processor.py` — `E8ConstrainedLogitsProcessor` implements the real `transformers.LogitsProcessor.__call__(input_ids, scores)` contract; recomputes each batch row's DFA state from scratch every call (correctness under beam-search reordering) instead of threading incremental state through `generate()`. Raises `BackendError` (fail-closed, not silently unconstrained) if a row's continuation is off-schema. 8 unit tests (`tests/test_e8_logits_processor.py`) plus 6 true end-to-end tests (`tests/test_e8_phase5_integration.py`) that call a real `model.generate()` (`hf-internal-testing/tiny-random-gpt2`) and verify every generated token is a valid DFA transition, including a non-vacuous check that EOS is only emitted from an accepting state (confirmed by inspecting actual generated token IDs, not assumed). **The processor's own design rationale — correctness under beam-search reordering — sat untested until this was explicitly checked**: added tests for `num_beams=4` (single prompt), `num_beams=3` combined with `batch_size=3` (9 total rows, the harder case where reordering happens per-prompt-group), and sampling-based generation (`do_sample=True`, `temperature=2.0`, `top_p=0.95`, across 5 seeds) — all pass, confirming masked-out (-inf) logits stay unreachable after softmax + multinomial sampling, not just under greedy argmax. Two more real bugs were found and fixed getting here: (1) `GPUTokenMaskCache` defaulted to CUDA regardless of the model's actual device, crashing a plain CPU model with a device-mismatch error — fixed by auto-detecting device from `model.parameters()` the same way `vocab_size` is auto-detected from `model.config`; (2) the getting-started doc's `[dev]` pip extra didn't exist (only `test` and `tokenizer` do) — fixed. |
| Starvation-state detection | ✅ | `TokenizerBridge._validate_no_starved_states()` — found by deliberately probing small/trimmed tokenizer vocabularies, not theoretical: a non-accepting DFA state with zero valid real-vocabulary token continuations produces an all-`(-inf)` logits row. Left unchecked this failed *silently and one step late* — greedy argmax over an all-identical-value row still returns some index, and the real failure only surfaced on the next generation step inside `E8ConstrainedLogitsProcessor` with a misleading "was this processor attached from the first generated token?" message that blamed the wrong thing. Reproduced concretely: regex pattern `{` starves state 0 against `hf-internal-testing/tiny-random-gpt2`'s trimmed 1000-token vocabulary (no token, of any length, decodes to text starting with `{`). Fixed by validating every non-accepting state has at least one real token continuation at `TokenizerBridge` construction time, raising a clear `BackendError` naming the actual cause immediately. Test: `tests/test_e8_tokenizer_bridge.py::test_starved_state_raises_clear_backend_error_at_construction`. Unlikely with a full byte-level BPE vocabulary (GPT-2, Qwen — guaranteed single-byte coverage); a real risk with small/custom tokenizers. |
| Other serving engines (vLLM, llama.cpp, SGLang, MLX) | ⬜ Not started | Only the Transformers `LogitsProcessor` path exists. The C ABI these would integrate through (`e8_runtime/c_api.py`) is unchanged and untested against any of them. vLLM doesn't natively support Windows (needs WSL/Linux) and MLX is Apple-only, so this item has real environment constraints on this machine regardless of priority. |
| Independent E8-vs-Outlines-vs-LLGuidance benchmark reproduction | ✅ | `scripts/benchmark_e8_vs_outlines.py` -> `e8-bench/results/e8_vs_outlines_benchmark.json`. Same real, unquantized `Qwen/Qwen1.5-0.5B` model, same regex pattern (`\(\d\d\d\) \d\d\d-\d\d\d\d`), same prompt, greedy decoding, 20 new tokens, batch_size=1, 5 timed repeats after 1 warmup call, on this machine's GTX 1660 Ti. **Deliberately does not involve Track B's vocabulary-quantization work** — isolates the constraint mechanism itself. Result: `e8_platform` 27.48 tok/s, `outlines_core` (Rust FSM) 26.17 tok/s, `outlines_llguidance` 26.02 tok/s, `unconstrained_baseline` 20.13 tok/s — all four within the same order of magnitude. E8 platform came out ~5-6% faster than both Outlines backends at this batch size, a real but modest result. All three constrained systems produced schema-valid output 5/5 times; the unconstrained baseline matched the target format 0/5 times, which is the actual point of constrained decoding (correctness), not raw throughput. **This does not reproduce anything resembling the previously-claimed "249× speedup."** That number, if real, almost certainly came from Track B's E8-lattice vocabulary/model compression, not from a schema-constraint mechanism — which is exactly the confound this benchmark was designed to avoid conflating. A real, previously-latent bug was found and fixed in the process of running this at Qwen scale: `TokenizerBridge`/`E8ConstrainedLogitsProcessor` defaulted `vocab_size` to `len(tokenizer)` (151646 for Qwen), but the model's actual logits width is `model.config.vocab_size` (151936 — Qwen pads its lm_head for hardware efficiency), which crashed `apply_batch` with an opaque tensor-shape error. Fixed by adding an optional `model=` constructor argument to auto-derive the correct vocab size, plus a clear `BackendError` (not a raw tensor-shape crash) if scores width still doesn't match. 2 new regression tests (`tests/test_e8_logits_processor.py::test_model_vocab_size_can_exceed_tokenizer_length`, `::test_vocab_size_mismatch_raises_clear_backend_error`). |
| Batched E8-vs-Outlines-vs-LLGuidance benchmark | ✅ | `scripts/benchmark_e8_vs_outlines_batched.py` -> `e8-bench/results/e8_vs_outlines_batched_benchmark.json` — the direct follow-up closing the batch_size=1 scope limit above. Outlines' `Generator` convenience API (installed version 1.3.1) only accepts a single string prompt, not a list, so it cannot batch through its own public API; to keep this fair rather than quietly falling back to N sequential single-prompt calls, this script uses Outlines' own raw per-backend logits processor (`outlines.backends.get_regex_logits_processor`, which does implement the standard `__call__(input_ids, scores)` contract) directly with a batched `model.generate()` call — the same way `E8ConstrainedLogitsProcessor` is used. Same real, unquantized `Qwen/Qwen1.5-0.5B`, GTX 1660 Ti, 5 timed repeats after 1 warmup per batch size. **Real result: E8's advantage over both Outlines backends grows with batch size**, consistent with (and now confirming end-to-end, not just at the isolated masking layer) the batched-GPU-masking hypothesis: batch=1: e8 25.1 tok/s vs. core 24.1 vs. llguidance 24.8 vs. baseline 18.7 (E8 ~+4% vs core); batch=4: e8 103.0 vs. core 99.0 vs. llguidance 94.6 vs. baseline 78.8 (E8 ~+4% vs core, +8.9% vs llguidance); batch=16: e8 383.0 vs. core 345.4 vs. llguidance 322.2 vs. baseline 294.5 (E8 +10.9%/+18.9%); batch=32: e8 439.2 vs. core 394.9 vs. llguidance 342.6 vs. baseline 343.3 (E8 +11.2%/+28.2%). All rows across all systems and batch sizes matched the target pattern (100% correctness) for the three constrained systems; the unconstrained baseline never matched. Still a real but modest advantage, not a dramatic one — nowhere near a "249×"-scale claim. |
| **E8-vs-XGrammar benchmark** | ✅ | `scripts/benchmark_e8_vs_xgrammar_batched.py` -> `e8-bench/results/e8_vs_xgrammar_batched_benchmark.json` — closes the credibility gap this doc flagged: XGrammar (CMU/MLC-AI) is the actual incumbent, default in vLLM/SGLang/TensorRT-LLM as of early 2026, reporting sub-40µs *mask-computation* time via context-independent/dependent token precomputation. Same exact methodology as the Outlines batched benchmark (same model/pattern/prompt/batch sweep/repeat count) via `xgrammar.contrib.hf.LogitsProcessor` (its own transformers integration; a fresh instance per call per its docstring, reusing the same compiled grammar). **Real result: E8 is competitive with XGrammar end-to-end, not behind it** — batch=1: e8 27.7 tok/s vs. xgrammar 28.3 (XGrammar ~+2%); batch=4: e8 112.2 vs. xgrammar 108.1 (E8 ~+4%); batch=16: e8 417.1 vs. xgrammar 407.2 (E8 ~+2%); batch=32: e8 481.4 vs. xgrammar 473.1 (E8 ~+2%). All five systems (adding baseline and both Outlines backends) land within roughly 10% of each other at every batch size tested. This does not contradict XGrammar's own sub-40µs mask-computation claim — that figure describes the isolated mask-application step, not full `model.generate()` throughput, which at this model/batch scale is dominated by the transformer forward pass itself; the constraint-application overhead XGrammar minimizes is a small enough fraction of total step time here that its architectural advantage doesn't show up as a large end-to-end gap. Whether that gap would widen at larger vocabularies, longer contexts, or bigger models is untested and not claimed either way. |
| VRAM footprint comparison | ✅ | `scripts/benchmark_vram_usage.py` -> `e8-bench/results/vram_usage_benchmark.json` — closes the one dimension the throughput benchmarks above didn't cover, since the original claims this project keeps checking itself against leaned on a VRAM number ("933MB"). Same model/pattern/GTX 1660 Ti, batch_size=16, one shared loaded model across all four systems so each system's number is its own incremental overhead, not model-loading cost. Model-only allocation: 906.0MB. Peak allocated during generation: `e8_platform` 979.7MB (+73.7MB over model-only), `outlines_core` 964.0MB (+58.0MB), `outlines_llguidance` 965.4MB (+59.4MB), `unconstrained_baseline` 970.3MB (+64.3MB) — all four within a ~16MB band, i.e. **no material VRAM difference between any of these constrained-decoding approaches**; the batch-16 KV-cache/activation overhead dwarfs any constraint-mechanism cost. E8's own mask-tensor overhead was directly measured at 8.1MB (`GPUTokenMaskCache`'s stacked `[states, vocab_size]` bool tensor for this 15-state pattern); Outlines' FSM index structures showed 0MB via `torch.cuda.memory_allocated()`, i.e. they're not GPU-resident tensors at all. Explicitly not claimed to match or refute the old "933MB" figure — that number describes a different (quantized) model's total footprint, not a delta, so it isn't a comparable quantity to what's measured here; this is simply a real, current data point for this platform. |

`transformers` is now declared as an optional extra (`pip install .[tokenizer]`, `pyproject.toml`) rather than a silent hard dependency — `e8_runtime/tokenizer_bridge.py` and `gpu_backend.py` don't import it directly (tokenizer is duck-typed), only `logits_processor.py` does, and it is not re-exported from `e8_runtime/__init__.py` to keep the base package importable without it.

### Phase VI — Ecosystem (from the original broader roadmap, still applicable once V lands)

⬜ CLI polish, package registries, IDE tooling, dashboards — deferred behind Phase V by design. Building adoption tooling before there's a real LLM integration to adopt puts the roadmap back into the pattern this whole audit pushed back on: infrastructure that describes capability the product doesn't have yet.

---

## Track B: Research (E8 attention / lattice representation) — explicitly separate, per the project's own stated principle

The planning documents were consistent on one point worth keeping: **research
must not gate the compiler platform, and the compiler platform must not
depend on research.** That boundary is enforced in this repo already
(`tests/test_e8_architecture.py` blocks production→research imports) and
should stay that way.

| Item | Status | Notes |
|---|---|---|
| E8 lattice as vocabulary quantizer (150k tokens → 240 centroids) | ⚠️ Claimed, unverified here | Lives in `neuro_symbolic`, not `e8_core`. The "why E8" justification (kissing number, sphere packing) is real mathematics; whether it's the *cause* of the measured speedup vs. general GPU engineering was explicitly flagged as untested by the planning documents themselves ("reviewer" feedback: "among the discrete representations evaluated," not "E8 is optimal"). |
| E8-snapped attention (attention surgery) | ⚠️ Claimed, unverified here | Perplexity delta (+0.0312%) and the attention computation diagram are documented but not reproduced in this session. Needs the ablation against Z8/D8/hypercube/PCA/PQ that the planning documents themselves called for and, per that same transcript, never fully executed with statistical rigor (seeds, CI, effect sizes named as gaps repeatedly). |
| Mechanistic analysis (attention entropy, snap-distance distributions) | ⬜ Not started | |
| RF-Snap / LatticeMemory | ⬜ Not started | Described as the most novel but least validated direction across the planning sessions. |

**Recommendation carried over from the planning documents' own reviewer
feedback, which this audit agrees with:** don't fold Track B claims into
Track A's release gates. If Track A (the compiler) reaches Phase V, Track B
can plug into it as one optional runtime backend rather than being the
platform's identity.

---

## Sequencing

```
Phase III.5 (close validation gaps)  ── cheap, mechanical, no new architecture
        │
Phase IV (frontend breadth)           ── same shape as existing frontends, additive
        │
Phase V (tokenizer + GPU + serving)   ── the actual hard, high-value work;
        │                                 everything before this is scaffolding
        │                                 without it
Phase VI (ecosystem/adoption tooling) ── deliberately gated behind Phase V
```

Track B (research) runs in parallel, isolated, and is not a prerequisite for
any Track A phase.

## What "done" means for each phase

A phase is complete only when:
- the relevant tests exist and pass (`pytest tests/`),
- any benchmark claim has a script under `scripts/` or `e8-bench/` that reproduces it,
- and the corresponding entry in `docs/compatibility.md`'s Verified Status Log is updated to match — not before.
