# E8 Specification Traceability Matrix

Every normative requirement below is linked to its implementation and to a
real, currently-passing test. Verify any row yourself:
`pytest tests/test_e8_traceability.py -v` (also runs as part of the full
suite). Requirement IDs are also usable as pytest markers
(`pytest -m "requirement"`); see `pyproject.toml` for marker registration.

An earlier planning document (outside this repo) presented a table in this
same shape naming test functions that did not exist anywhere in the codebase.
This file replaces that with real links, generated to match
`tests/test_e8_traceability.py`.

| Requirement ID | Description | Code Implementation | Verifying Test |
| :--- | :--- | :--- | :--- |
| **IR-001** | There SHALL be exactly one start state with ID 0 (no duplicate state IDs, state 0 present). | [`IRValidator.validate`](../e8_core/pass_manager.py) | [`test_ir_start_state`](../tests/test_e8_traceability.py) |
| **IR-002** | State numbering SHALL be deterministic and sequential after canonicalization. | [`CanonicalizePass`](../e8_core/pass_manager.py) | [`test_canonical_path`](../tests/test_e8_traceability.py) |
| **IR-003** | All states in optimized IR SHALL be reachable from the start state. | [`ReachabilityPass`](../e8_core/pass_manager.py) | [`test_reachability`](../tests/test_e8_traceability.py) |
| **E8C-014** | Package metadata SHALL contain the compiler and artifact versions, and this SHALL survive a save/load round trip. | [`ArtifactBuilder`](../e8_core/artifact_builder.py) | [`test_artifact_metadata`](../tests/test_e8_traceability.py) |
| **BE-001** | All five existing backends (ReferenceRuntime, ExecutionBackend, VerificationBackend, StreamingRuntime, C ABI) SHALL agree on Accept/Reject, Final State, and Allowed Token Mask (where exposed) for identical input. | [`ReferenceRuntime`](../e8_runtime/reference.py), [`StreamingRuntime`](../e8_runtime/streaming.py), [`c_api`](../e8_runtime/c_api.py) | [`test_exhaustive_backend_matrix_on_random_walks`](../tests/test_e8_backend_equivalence.py) |
| **DET-001** | Compilation under `profile="deterministic"` SHALL be byte-for-byte reproducible regardless of `PYTHONHASHSEED` (single-OS; not a cross-platform guarantee -- see below). | [`Compiler`](../e8_core/compiler.py) | [`test_binary_determinism_hash_seed_independent`](../tests/test_e8_determinism.py) |
| **DET-002** | Compilation under `profile="deterministic"` SHALL produce a structurally identical in-memory `ConstraintIR` for identical input. | [`RegexFrontend`](../e8_frontends/regex_frontend.py), [`Compiler`](../e8_core/compiler.py) | [`test_ir_determinism_deterministic_profile`](../tests/test_e8_determinism.py) |
| **DET-003** | Every optimizer profile SHALL accept/reject the same language for identical input, independent of binary/IR-level differences between profiles. | [`Compiler`](../e8_core/compiler.py) (`CompilerProfile` subclasses) | [`test_semantic_determinism_across_profiles`](../tests/test_e8_determinism.py) |

## Status of requirements not (yet) tracked here

The traceability concept from the earlier planning document was broader than
what's implemented. Rather than list more IDs with no backing test, here is
an honest accounting of related but currently-untracked areas:

* Cross-platform (Windows/Linux/macOS) byte-identity is **not verified** --
  see `docs/compatibility.md` for what was actually checked (DET-001: hash-seed
  independence on this single Windows machine) versus what would require a
  real multi-OS CI matrix.
* Structurally-valid-but-malformed artifact rejection (invalid-but-in-range
  state IDs, unreachable accept states, unsupported-but-well-formed version
  fields) is partially covered (duplicate/missing start states, out-of-range
  transition references) but not yet a dedicated, ID-tagged fuzz corpus --
  see `tests/test_e8_malformed_artifacts.py`.
