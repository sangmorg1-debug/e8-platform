# E8 Release Process

This document defines the release checklist and E8's canonical "Definition of Done".

## Definition of Done (DoD)

A feature is considered complete and ready for release only if:
*   ✓ **Specification**: Normative specs written or updated under `e8-spec/`.
*   ✓ **ADR/RFC**: Decisions are approved and logged.
*   ✓ **Tests**: Unit tests, compatibility tests, and property-based tests are added and pass.
*   ✓ **Conformance**: Verify execution conforms to `Corpus-0001` (Release: 2026.1).
*   ✓ **Documentation**: READMEs, SDK guides, and CLI references updated.
*   ✓ **CLI Expose**: Subcommands exposed and verify option parsing.
*   ✓ **Changelog**: Release entries added in `C:\Custom\changelog.md`.

## Stable Test Corpus Identifiers

We track performance and validation using immutable identifiers. These are
real, backed by `e8-bench/corpus/Corpus-000N/manifest.json` (golden SHA-256
per entry), `scripts/corpus_conformance.py`, and `tests/test_e8_corpus.py`
-- not prose declarations. A frozen corpus's `regenerate_corpus()` call
raises `RuntimeError` rather than silently updating its golden hashes; a
behavior change gets a new corpus ID instead.

*   **Corpus-0001** (Release: 2026.1, frozen): Canonical JSON boolean and basic regex fixtures.
*   **Corpus-0002** (Release: 2026.2, frozen): Extended schemas -- nested JSON objects, numeric constraints, multi-quantifier regex. Covers deeper *nesting*, not true recursive/self-referential grammars (unsupported by any frontend).
*   **Corpus-0003** (Release: 2026.3, frozen): Unicode stress tests -- non-ASCII literals and explicit non-ASCII character-class ranges. Known scope limit: the regex frontend's `.` wildcard is ASCII-only and does not match arbitrary Unicode.
*   **Corpus-0004** (Release: 2026.4, frozen): XML Schema frontend fixtures (Phase IV) -- simple string elements, nested objects with attributes and typed children.
*   **Corpus-0005** (Release: 2026.5, frozen): OpenAPI frontend fixtures (Phase IV) -- response body and request body extraction from a shared OpenAPI document.
*   **Corpus-0006** (Release: 2026.6, frozen): EBNF frontend fixtures (Phase IV) -- non-terminal reuse and repeated grouped alternation.
*   **Corpus-0007** (Release: 2026.7, frozen): SQL frontend fixtures (Phase IV) -- SELECT/FROM/WHERE subset over two distinct table schemas.
*   **Corpus-0008** (Release: 2026.8, frozen): GraphQL frontend fixtures (Phase IV) -- flat and nested-object selection sets.

Check conformance yourself: `python scripts/corpus_conformance.py --all`.
