# E8 Validation Report — 2026-07-07

## Environment

- Commit: uncommitted working tree on top of `a24674e03488a3359fd63d22f97f415061c5fc5c`
  (all `e8_core`/`e8_runtime`/`e8_frontends`/`e8_cli`/`e8-spec`/`e8-bench` work is untracked/uncommitted as of this report)
- Platform: Windows-10-10.0.26200-SP0, Python 3.11.9 (MSC v.1938 64-bit)
- GPU: NVIDIA GeForce GTX 1660 Ti (CUDA available) — not relevant to this platform's own tests (no GPU code path exists in `e8_runtime`), noted for completeness only

## Test Results

- `pytest tests/`: **255 passed, 0 failed**, ~20s (full repo suite, includes unrelated `neuro_symbolic` tests alongside the e8 compiler platform's own)
- `python scripts/corpus_conformance.py --all`: **9/9 PASS** (Corpus-0001: 3/3, Corpus-0002: 3/3, Corpus-0003: 3/3)

## Gate-by-Gate Status (vs. `docs/E8_VALIDATION_PLAN.md`)

| Gate | Status |
|---|---|
| Unit / integration tests | PASS (255/255) |
| Specification traceability (IR-001/002/003, E8C-014, DET-001/002/003, BE-001) | PASS — `docs/spec_traceability.md`, `tests/test_e8_traceability.py`, `tests/test_e8_determinism.py`, `tests/test_e8_backend_equivalence.py` |
| Backend equivalence (BE-001) | PASS — 5 backends, 6 corpus items, random-walk + empty-sequence probes |
| Binary determinism (DET-001) | PASS — 5 `PYTHONHASHSEED` values, single OS (Windows) |
| IR determinism (DET-002) | PASS — 5 regex patterns |
| Semantic determinism (DET-003) | PASS — 4 patterns × 6 profiles |
| Cross-platform binary determinism | **NOT VERIFIED** (no multi-OS CI) — explicitly out of scope per plan |
| Malformed-artifact rejection | PASS — 11 cases in `tests/test_e8_malformed_artifacts.py` |
| Corpus conformance | PASS — 9/9 across 3 frozen corpora |
| Golden artifact regression | PASS — `json_boolean.e8c` |
| Pipeline fuzzing | PASS — 0 failures across 1,100+ random patterns generated across earlier ad hoc runs this session (seeds 1, 7, 99, 12345, 1234) via `e8_cli/pipeline_fuzzer.py` |
| Mutation testing | REPORTED, not a gate — see `e8-bench/results/mutation_testing.json`: scores 64.71%–92.31% across a 5-item corpus (regex_literal 84.62%, regex_alt 92.31%, regex_plus 81.82%, regex_star_class 64.71%, json_schema_object 88.10%) |
| Typed error hierarchy | PASS — `tests/test_e8_errors.py`, all raise sites in `e8_core`/`e8_frontends`/`e8_runtime` converted |
| Documentation honesty | PASS — `docs/compatibility.md` Verified Status Log updated same-session |

## Benchmark Numbers

- `e8-bench/results/platform_benchmark.json`: compile-time/artifact-size scaling for regex and JSON Schema corpora, runtime lookup latency 8–83µs/call scaling linearly with transition count (172→2608 transitions).
- `e8-bench/results/mutation_testing.json`: see mutation testing row above.

## Known Issues at This Snapshot

- No GPU execution backend exists (`VerificationBackend`/`ExecutionBackend` are pure-Python linear scans).
- No tokenizer integration exists (equivalence classes are one-per-ASCII-character, not real vocabulary entries).
- Optimizer profiles (`speed`/`balanced`/`deterministic`/`tiny`/`memory`) all run identical passes — no DFA minimization, mask dedup, or layout optimization exists yet.
- `DecoderRuntime`/`VerificationRuntime` class names from earlier planning documents were never built as separate classes; their roles are filled by `ExecutionBackend`/`VerificationBackend` respectively (see `tests/test_e8_backend_equivalence.py` docstring).
- Cross-platform determinism is unverified (single-machine session, Windows only).

See `docs/E8_PLATFORM_ROADMAP.md` for what closes these gaps next (Track A only, per explicit direction this session).
