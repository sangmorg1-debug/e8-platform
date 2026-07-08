# E8 Compiler Platform — Validation Plan (Normative)

This document defines what must be true before a release. It does **not**
contain dated execution results, test counts, or benchmark numbers — those
belong in a separate, per-run `docs/validation_reports/validation_report_<date>.md`
(see `docs/validation_reports/README.md`). Keeping them apart means this
plan doesn't accumulate stale numbers as the codebase changes, and a report
can be regenerated any time without editing the normative document.

This split was itself a gap: an earlier planning document (outside this
repo) embedded a "Phase III Execution Results" section with a specific test
count and duration directly inside its own validation plan, which is exactly
what this document avoids.

## Validation Hierarchy

```
Specification (docs/spec_traceability.md)
        |
Implementation (e8_core / e8_runtime / e8_frontends / e8_cli)
        |
Reference Oracle (ReferenceRuntime)
        |
Backend Equivalence (BE-001)
        |
Corpus Conformance (Corpus-0001/0002/0003)
        |
Release Gate (this document)
```

## Release Gates

| Category | Gate | Verified by | Required for 1.0 |
|---|---|---|---|
| Unit / integration tests | 100% pass | `pytest tests/` | Yes |
| Specification traceability | IR-001, IR-002, IR-003, E8C-014, DET-001/002/003, BE-001 linked to real tests | `docs/spec_traceability.md` | Yes |
| Backend equivalence | ReferenceRuntime, ExecutionBackend, VerificationBackend, StreamingRuntime, C ABI agree on accept/reject, final state, allowed mask | `tests/test_e8_backend_equivalence.py` (BE-001) | Yes |
| Binary determinism | Byte-identical `.e8c` output across `PYTHONHASHSEED` values, single OS | `tests/test_e8_determinism.py` (DET-001) | Yes |
| IR determinism | Structurally identical `ConstraintIR` for identical input under `profile="deterministic"` | `tests/test_e8_determinism.py` (DET-002) | Yes |
| Semantic determinism | Identical accept/reject language across all optimizer profiles | `tests/test_e8_determinism.py` (DET-003) | Yes |
| Cross-platform binary determinism | Byte-identical `.e8c` output across Windows/Linux/macOS | Not verified — no multi-OS CI exists | **No — explicitly out of scope until CI exists** |
| Malformed-artifact rejection | Invalid state IDs, duplicate/missing start states, out-of-range IDs, unsupported layout versions, malformed metadata shapes all fail cleanly with a typed `E8Error`, never a raw builtin exception or crash | `tests/test_e8_malformed_artifacts.py` | Yes |
| Corpus conformance | Frozen corpora (Corpus-0001/0002/0003) compile to their recorded golden hashes; regeneration of a frozen corpus fails loudly | `tests/test_e8_corpus.py`, `scripts/corpus_conformance.py` | Yes |
| Golden artifact regression | `json_boolean.e8c` byte-for-byte stable | `tests/test_e8_golden.py` | Yes |
| Pipeline fuzzing | Full frontend->optimize->package->C ABI->backends->export chain, 0 crashes | `e8_cli/pipeline_fuzzer.py` / `e8 fuzz-pipeline` | Yes |
| Mutation testing | Mutation score computed and reported (IR-level, not source-code) | `e8_cli/mutation_tester.py` | **No — infrastructure required, but no minimum score threshold is a 1.0 blocker; report the real number** |
| Typed error hierarchy | Every raise site uses `e8_core.errors.*`, not bare builtins, while remaining catchable the old way | `tests/test_e8_errors.py` | Yes |
| Documentation honesty | `docs/compatibility.md` "Verified Status Log" matches what's actually true, updated same-session as any capability change | Manual review at release time | Yes |

## Explicitly Out of Scope for 1.0

These are named so they aren't silently assumed to be covered:

- Cross-platform (Windows/Linux/macOS) byte-identity — requires a multi-OS CI matrix that doesn't exist.
- Source-code mutation testing (e.g. via `mutmut` against `e8_core`'s Python) — the mutation harness mutates compiled IR, not compiler source.
- External-toolchain round-trip verification for C++/Rust/TS exports — `e8 fuzz-pipeline`'s "isomorphic round-trip check" is a data-level check (exported text embeds the right counts), not an actual `gcc`/`rustc`/`tsc` invocation.
- Tokenizer integration / real LLM vocabulary support — see `docs/E8_PLATFORM_ROADMAP.md` Phase V.
- GPU execution backend — same.

## Process

1. Before tagging a release, run `pytest tests/` and `python scripts/corpus_conformance.py --all`.
2. Generate a dated report under `docs/validation_reports/` recording the actual results (see that directory's README for the template).
3. Update `docs/compatibility.md`'s Verified Status Log to match reality — do not let it drift ahead of what's actually built.
4. If any gate marked "Required for 1.0: Yes" fails, do not release.
