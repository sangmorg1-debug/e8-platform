# E8 Compatibility Promise

To ensure long-term stability for E8 compiler platforms, we enforce the following compatibility contracts.

For release gates and their pass/fail status, see `docs/E8_VALIDATION_PLAN.md`
(normative, no dated numbers) and `docs/validation_reports/` (dated execution
evidence per run) -- these used to be conflated into one document that
accumulated stale execution data every time it was edited.

## Compatibility Matrix

*   **IR vN** is guaranteed to compile and run across all runtime releases `Runtime vN.x`.
*   **Compiled Artifacts (.e8c) vN** remain byte-for-byte readable by `Runtime vN.x` engines.
*   **CLI vN.x** maintains structural compatibility with specs versioned under `e8-spec vN.x`.

## Breaking Changes Policy

Any breaking change in the public SDK, IR schemas, or FSM format requires:
1.  A new major version tag.
2.  A migration utility (e.g. `e8 migrate`).
3.  A formal compatibility notice documented in this guide.

## Exporter Scope (`e8 export --format cpp|rust|ts`)

The C++/Rust/TypeScript exporters emit **static data tables** (state count,
transition list, mask/token tables, accepting-state list) generated directly
from the compiled `ConstraintIR`. They do not emit a bundled lookup/execution
function (e.g. `get_next_state`, `get_allowed_mask`) in the target language --
consuming code must implement the transition-lookup loop itself against the
exported tables. Verified by inspection of `e8_backends/exporters.py` during
the Phase III audit.

## Verified Status Log

Entries below record what has actually been measured or exercised, as
distinct from what is described elsewhere as a design goal:

*   **Binary artifact format**: `ARTIFACT_LAYOUT_VERSION` bumped 1 -> 2 during
    the Phase III audit to add a genuine state table section (previously
    states were reconstructed from transition endpoints only, which silently
    dropped isolated/zero-transition states on save/load -- see
    `tests/test_e8_regressions.py`).
*   **Runtime lookup latency**: `VerificationBackend`/`ExecutionBackend` are
    pure-Python linear scans over `ir.transitions`/`ir.masks` with no
    GPU/CUDA/tensor code. Measured on this machine at ~8-80 microseconds per
    call, scaling roughly linearly with transition count (172 -> 2608
    transitions, 8us -> 83us) -- see `scripts/benchmark_e8_platform.py` and
    `e8-bench/results/platform_benchmark.json`. This is **not** constant-time
    and is roughly two orders of magnitude slower than the "0.301us GPU
    lookup" figures quoted for the separate, older `neuro_symbolic` module;
    the two are not the same codebase.
*   **Optimizer profiles**: `speed`/`tiny`/`memory` now run a real
    `MinimizationPass` (`e8_core/pass_manager.py`) between `ReachabilityPass`
    and `CanonicalizePass` -- Moore's partition-refinement algorithm,
    merging language-equivalent states. Measured, real reductions on the
    existing corpus: `true|false` 10->8 states, `a(b|c)*d` 5->3 states;
    already-minimal patterns (`ab+`) are correctly a no-op. 10 dedicated
    unit tests (`tests/test_e8_minimization.py`) verify accept/reject
    behavior is identical before/after minimization (exhaustively over up
    to 2000 probe strings per pattern), determinism, and that the start
    state's ID-0 invariant holds. `balanced` and `deterministic` are
    deliberately left unminimized: `e8-bench`'s frozen corpora and golden
    artifact are both compiled and hash-checked under
    `profile="deterministic"`, and changing that profile's output would
    trip the frozen-corpus regeneration guard for a change that was never
    deliberately versioned as a new corpus. No mask deduplication or
    layout-optimization pass exists yet.
*   **Frontends still compile to a character-level DFA** (one equivalence
    class per literal ASCII character code point in `e8_core` itself) --
    that has not changed. What changed in Phase V is a bridge *on top* of
    that DFA: `e8_runtime/tokenizer_bridge.py`'s `TokenizerBridge` decodes
    every vocabulary token of a real HF tokenizer and walks its characters
    through the DFA once per state at load time, so a real subword
    vocabulary can be used to constrain generation without the compiler
    itself needing to know about tokens. Verified against
    `hf-internal-testing/tiny-random-gpt2` (1000 tokens, ~5.6ms precompute),
    full `gpt2` (50257 tokens, ~312ms precompute), and `Qwen/Qwen1.5-0.5B`
    (151646 tokens, the actual target model: ~0.97s precompute for a
    10-state regex, ~2.31s for a 39-state JSON schema -- see
    `scripts/benchmark_qwen_tokenizer_bridge.py` ->
    `e8-bench/results/qwen_tokenizer_bridge_benchmark.json`). This is a
    one-time load-time cost per (IR, tokenizer) pair, not a per-generation-
    step cost; not yet measured for automata with hundreds+ of states. See
    `tests/test_e8_tokenizer_bridge.py` (8 tests, run against the fast tiny
    tokenizer -- the Qwen-scale script is deliberately excluded from the
    pytest suite since it's too slow to run on every invocation).
*   **GPU-backed mask application** (`e8_runtime/gpu_backend.py`,
    `GPUTokenMaskCache`, built during Phase V): converts each state's
    allowed-token-id list into a dense `torch.BoolTensor`; `apply()` masks a
    real logits tensor in one op. Measured on this machine (GTX 1660 Ti,
    GPT-2/50257-vocab, `scripts/benchmark_gpu_mask.py` ->
    `e8-bench/results/gpu_mask_benchmark.json`): pure-Python list-scan
    masking ~7.05ms/call vs. CPU tensor masking ~0.104ms/call (68x) vs.
    single-call CUDA tensor masking ~0.426ms/call -- **CUDA is slower than
    the CPU tensor path** for this single, unbatched mask application,
    because kernel-launch/synchronize overhead dominates.
*   **Batched GPU mask application** (`GPUTokenMaskCache.apply_batch`/
    `apply_batch_`, built as the direct follow-up to the single-row
    benchmark above): stacks all states' masks into one
    `[num_states, vocab_size]` tensor at load time and gathers a whole
    batch's masks with a single `index_select` + one `masked_fill_` --
    tests the specific hypothesis that GPU only wins once launch overhead
    is amortized across a batch. Measured, on the same machine/vocab
    (`scripts/benchmark_batched_gpu_mask.py` ->
    `e8-bench/results/batched_gpu_mask_benchmark.json`): CPU still wins at
    batch_size=1 (0.140ms vs. 0.658ms CUDA), but CUDA overtakes CPU by
    batch_size=4 (0.163ms vs. 0.447ms) and the gap widens to 10.9x at
    batch_size=16 and 18.2x at batch_size=64. Confirmed, not assumed: GPU
    masking is a real win at realistic multi-sequence serving batch sizes,
    and a real loss for single-sequence generation.
*   **Transformers `LogitsProcessor` integration** (`e8_runtime/logits_processor.py`,
    `E8ConstrainedLogitsProcessor`, built during Phase V): the first real
    connection from this platform's Constraint IR to an actual
    `model.generate()` call. Recomputes each batch row's DFA state from the
    full `input_ids` history every call (correct under beam-search
    reordering) rather than trusting incremental state. 8 direct unit tests
    (`tests/test_e8_logits_processor.py`) plus 6 true end-to-end tests
    (`tests/test_e8_phase5_integration.py`) that run a real
    `hf-internal-testing/tiny-random-gpt2` `model.generate()` call and
    confirm every generated token is a valid DFA transition and that EOS is
    only ever emitted from an accepting state -- confirmed non-vacuously by
    inspecting the actual generated token IDs, not assumed from the
    mechanism alone. Only the Transformers path exists; vLLM/llama.cpp/
    SGLang/MLX integrations are **not started** -- see `gpu_execution` and
    `tokenizer_integration` in `e8-spec/capabilities.json`, updated to
    reflect this real (but Transformers-only, non-batched-GPU) scope rather
    than `"planned"`.
*   **Beam search and sampling correctness** (found as a real verification
    gap, not theoretical): the processor's own design rationale --
    recompute DFA state from scratch every call so beam reordering can't
    desync it -- had never actually been run against `num_beams>1` or
    `do_sample=True`. Added and passing: `num_beams=4` single-prompt beam
    search, `num_beams=3` combined with `batch_size=3` (9 total rows, the
    harder per-prompt-group reordering case), and sampling
    (`do_sample=True`, `temperature=2.0`, `top_p=0.95`, across 5 seeds) --
    confirming masked-out (-inf) logits stay unreachable after softmax +
    multinomial sampling, not just under greedy argmax. Two more real bugs
    were found and fixed in the process: (1) `GPUTokenMaskCache` defaulted
    to CUDA regardless of the model's actual device, crashing a plain CPU
    model with a device-mismatch error -- fixed by auto-detecting device
    from `model.parameters()`, the same pattern as the `vocab_size` fix
    above; (2) `docs/getting-started/README.md` referenced a `[dev]` pip
    extra that doesn't exist (only `test` and `tokenizer` do) -- fixed, and
    a verified-working end-to-end example added to that doc.
*   **Starvation-state detection** (`TokenizerBridge._validate_no_starved_states`,
    found by deliberately probing small/trimmed tokenizer vocabularies, not
    theoretical): a non-accepting DFA state with zero valid real-vocabulary
    token continuations produces an all-`(-inf)` logits row. Left unchecked,
    this failed *silently and one step late*: greedy argmax over an
    all-identical-value row still returns some index, and the real failure
    only surfaced on the *next* generation step, inside
    `E8ConstrainedLogitsProcessor`, with a misleading
    "was this processor attached from the first generated token?" message
    that blamed the wrong thing -- the actual cause is upstream (the
    tokenizer's vocabulary can't represent a required character at all).
    Reproduced concretely: the regex pattern `{` starves state 0 against
    `hf-internal-testing/tiny-random-gpt2`'s trimmed 1000-token vocabulary
    (no single token, of any length, decodes to text starting with `{`).
    Fixed by validating every non-accepting state has at least one real
    token continuation at `TokenizerBridge` construction time, raising a
    clear `BackendError` naming the actual cause immediately, rather than
    letting it surface confusingly mid-generation. See
    `tests/test_e8_tokenizer_bridge.py::test_starved_state_raises_clear_backend_error_at_construction`.
    Unlikely with a full byte-level BPE vocabulary (GPT-2, Qwen) since those
    guarantee single-byte coverage; a real risk with small/custom
    tokenizers.
*   **Independent E8-vs-Outlines-vs-LLGuidance benchmark reproduction**
    (`scripts/benchmark_e8_vs_outlines.py` ->
    `e8-bench/results/e8_vs_outlines_benchmark.json`): same real,
    unquantized `Qwen/Qwen1.5-0.5B` model, same regex pattern, greedy
    decoding, batch_size=1, on this machine's GTX 1660 Ti --
    deliberately without Track B's vocabulary-quantization work, to isolate
    the constraint mechanism itself. Result: `e8_platform` 27.48 tok/s,
    `outlines_core` 26.17 tok/s, `outlines_llguidance` 26.02 tok/s,
    `unconstrained_baseline` 20.13 tok/s -- all four within the same order
    of magnitude; E8 came out ~5-6% faster than both Outlines backends at
    this batch size, a real but modest result. **This does not reproduce
    anything resembling the previously-claimed "249x speedup"** -- that
    number, if real, almost certainly came from Track B's E8-lattice
    vocabulary/model compression, not from a schema-constraint mechanism,
    which is exactly the confound this benchmark was designed to avoid.
    All three constrained systems produced schema-valid output 5/5 times;
    the unconstrained baseline matched the target format 0/5 times.
    A real, previously-latent bug surfaced running this at Qwen scale:
    `TokenizerBridge`/`E8ConstrainedLogitsProcessor` defaulted `vocab_size`
    to `len(tokenizer)` (151646 for Qwen), but the model's real logits
    width is `model.config.vocab_size` (151936 -- Qwen pads its lm_head),
    which crashed `apply_batch` with an opaque tensor-shape error. Fixed by
    adding an optional `model=` constructor argument to auto-derive the
    correct vocab size, plus a clear `BackendError` if scores width still
    doesn't match -- see `tests/test_e8_logits_processor.py::test_model_vocab_size_can_exceed_tokenizer_length`
    and `::test_vocab_size_mismatch_raises_clear_backend_error`.
*   **Batched E8-vs-Outlines-vs-LLGuidance benchmark**
    (`scripts/benchmark_e8_vs_outlines_batched.py` ->
    `e8-bench/results/e8_vs_outlines_batched_benchmark.json`): the direct
    follow-up to the batch_size=1 result above, closing that scope limit.
    Outlines' `Generator` convenience API (installed version 1.3.1) only
    accepts a single string prompt, not a list, so it cannot batch through
    its own public API; to keep this fair rather than quietly falling back
    to N sequential single-prompt calls, this script uses Outlines' own raw
    per-backend logits processor (`outlines.backends.get_regex_logits_processor`,
    which does implement the standard `__call__(input_ids, scores)`
    contract) directly with a batched `model.generate()` call, the same
    way `E8ConstrainedLogitsProcessor` is used -- verified working before
    being used for timing. Same real, unquantized `Qwen/Qwen1.5-0.5B`, GTX
    1660 Ti, 5 timed repeats after 1 warmup per batch size. **E8's
    advantage over both Outlines backends grows with batch size**,
    confirming end-to-end (not just at the isolated masking layer) the
    batched-GPU-masking hypothesis: batch=1: e8 25.1 tok/s vs. core 24.1 vs.
    llguidance 24.8 vs. baseline 18.7 (E8 ~+4% vs core); batch=4: e8 103.0
    vs. core 99.0 vs. llguidance 94.6 vs. baseline 78.8 (E8 ~+4%/+8.9%);
    batch=16: e8 383.0 vs. core 345.4 vs. llguidance 322.2 vs. baseline
    294.5 (E8 +10.9%/+18.9%); batch=32: e8 439.2 vs. core 394.9 vs.
    llguidance 342.6 vs. baseline 343.3 (E8 +11.2%/+28.2%). All rows across
    all systems and batch sizes matched the target pattern for the three
    constrained systems (100% correctness); the unconstrained baseline
    never matched. Still a real but modest advantage overall -- nowhere
    near a "249x"-scale claim.
*   **E8-vs-XGrammar benchmark** (`scripts/benchmark_e8_vs_xgrammar_batched.py`
    -> `e8-bench/results/e8_vs_xgrammar_batched_benchmark.json`): closes a
    credibility gap this doc previously flagged explicitly -- XGrammar
    (CMU/MLC-AI) is the actual incumbent, default in vLLM/SGLang/TensorRT-LLM
    as of early 2026, reporting sub-40us *mask-computation* time via
    context-independent/dependent token precomputation, a different (likely
    smarter) algorithm than E8's current full per-state precomputation.
    Same exact methodology as the Outlines batched benchmark above (same
    model/pattern/prompt/batch sweep/repeat count), via
    `xgrammar.contrib.hf.LogitsProcessor` (its own transformers integration;
    a fresh instance per call per its own docstring, reusing the same
    compiled grammar -- the actual compilation cost is paid once per batch
    size like every other system's one-time setup, not per call).
    **Result: E8 is competitive with XGrammar end-to-end, not behind it.**
    batch=1: e8 27.7 tok/s vs. xgrammar 28.3 (XGrammar ~+2%); batch=4: e8
    112.2 vs. xgrammar 108.1 (E8 ~+4%); batch=16: e8 417.1 vs. xgrammar
    407.2 (E8 ~+2%); batch=32: e8 481.4 vs. xgrammar 473.1 (E8 ~+2%). All
    five systems in this run (E8, XGrammar, Outlines-core, llguidance,
    baseline) land within roughly 10% of each other at every batch size.
    This does not contradict XGrammar's own sub-40us mask-computation
    claim -- that figure describes the isolated mask-application step, not
    full `model.generate()` throughput, which at this model/batch scale is
    dominated by the transformer forward pass itself, making the
    constraint-application overhead XGrammar minimizes a small enough
    fraction of total step time that its architectural advantage doesn't
    show up as a large end-to-end gap here. Whether that gap widens at
    larger vocabularies, longer contexts, or bigger models is untested and
    not claimed either way.
*   **VRAM footprint comparison** (`scripts/benchmark_vram_usage.py` ->
    `e8-bench/results/vram_usage_benchmark.json`): closes the one dimension
    the throughput benchmarks above didn't cover -- the original claims
    this project keeps checking itself against leaned on a VRAM number
    ("933MB"). Same model/pattern/GTX 1660 Ti, batch_size=16, one shared
    loaded model across all four systems so each system's number is its
    own incremental overhead, not model-loading cost. Model-only
    allocation: 906.0MB. Peak allocated during generation: `e8_platform`
    979.7MB (+73.7MB), `outlines_core` 964.0MB (+58.0MB),
    `outlines_llguidance` 965.4MB (+59.4MB), `unconstrained_baseline`
    970.3MB (+64.3MB) -- all four within a ~16MB band: **no material VRAM
    difference between any of these approaches**; batch-16 KV-cache/
    activation overhead dwarfs any constraint-mechanism cost. E8's own
    mask-tensor overhead was directly measured at 8.1MB (`GPUTokenMaskCache`'s
    stacked tensor for this 15-state pattern); Outlines' FSM index structures
    showed 0MB via `torch.cuda.memory_allocated()` -- not GPU-resident
    tensors at all. Explicitly not claimed to match or refute the old
    "933MB" figure -- that describes a different (quantized) model's total
    footprint, not a delta, so it isn't a comparable quantity to what's
    measured here; this is simply a real, current data point for this
    platform.
*   **Reference oracle & backend equivalence** (built during this audit, not
    present before it): `e8_runtime.ReferenceRuntime` is a deliberately
    naive, independently-implemented interpreter used to cross-check
    `VerificationBackend`, `ExecutionBackend`, and the C ABI. All four agree
    on accept/reject and allowed-token-mask outcomes across the current
    corpus -- see `tests/test_e8_backend_equivalence.py` (13 passing cases).
    `DecoderRuntime`/`StreamingRuntime`/`VerificationRuntime` classes named
    in earlier planning documents do not exist and were not built; only
    `ReferenceRuntime`, `VerificationBackend`, and `ExecutionBackend` do.
*   **Typed error hierarchy** (`e8_core/errors.py`, built during this audit):
    `CompileError`/`FrontendError`/`ValidationError`/`ArtifactError`/
    `BackendError`/`VerificationError` now genuinely exist and are raised
    throughout `e8_core`, `e8_frontends`, and `e8_runtime`, each multiply-
    inheriting the builtin exception type it replaced for backward
    compatibility -- see `tests/test_e8_errors.py`.
*   **Requirement traceability**: `docs/spec_traceability.md` links IR-001,
    IR-002, IR-003, and E8C-014 to real, currently-passing tests in
    `tests/test_e8_traceability.py`. Coverage is narrower than a full
    specification would need (four requirements, not an exhaustive list) --
    see that file's "Status of requirements not (yet) tracked here" section.
*   **Mutation testing** (`e8_cli/mutation_tester.py`, built during this
    audit; no such infrastructure existed before it, not even a stub):
    mutates compiled `ConstraintIR` (remove a transition, flip an accept
    flag, retarget a transition, shrink a mask) and checks whether a
    coverage-guided oracle corpus detects the change. Real, measured scores
    on the current corpus (`e8-bench/results/mutation_testing.json`):
    65-92% depending on the automaton. This is genuinely below the "&ge;95%"
    figure named as a future goal in earlier planning documents -- reported
    honestly rather than adjusted to hit that number. Scope note: this
    mutates the compiled automaton, not `e8_core`'s Python source code
    (source-code mutation testing, e.g. via `mutmut`, was not attempted).
*   **End-to-end pipeline fuzzing** (`e8_cli/pipeline_fuzzer.py` /
    `e8 fuzz-pipeline`, built during this audit): exercises the full chain
    (random regex -> frontend -> PassManager -> `.e8c` packaging -> C ABI
    load -> ExecutionBackend/ReferenceRuntime cross-check -> C++/Rust/TS
    export) end to end. 0 failures across 1,100+ random patterns run during
    this audit. "Isomorphic round-trip compilation check" from earlier
    planning documents is implemented as a data-level isomorphism check
    (exported text embeds the same state count as the in-memory IR) -- it
    does **not** invoke an external C++/Rust/TypeScript toolchain, none is
    assumed installed.
*   **Determinism, single-OS**: compiling the same corpus under
    `profile="deterministic"` across several `PYTHONHASHSEED` values
    (including OS-randomized) on this Windows machine produces byte-
    identical SHA-256 hashes every time -- see
    `tests/test_e8_determinism.py`. This is real evidence against the
    classic single-process Python nondeterminism risk (set iteration order).
    It is explicitly **not** evidence of cross-platform (Windows/Linux/
    macOS) byte identity, which was asserted as a release gate in an earlier
    planning document without any multi-OS CI to back it -- that remains
    unverified here and is marked `"unverified"` (not `"planned"` or
    `"stable"`) in `e8-spec/capabilities.json`.
