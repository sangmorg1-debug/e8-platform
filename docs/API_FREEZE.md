# E8 API Freeze & Semantic Versioning Policy

This document lists the frozen public APIs and explains the Semantic Versioning rules governing E8.

## Frozen Public APIs

1.  **CLI Command Names and Arguments**:
    *   `e8 compile`, `e8 inspect`, `e8 verify`, `e8 explain`, `e8 visualize`, `e8 export`, `e8 fuzz`, `e8 certify`, `e8 registry`, `e8 migrate`, `e8 doctor`, `e8 capabilities`, `e8 profile`.
    *   `e8 fuzz-pipeline` (additive; full frontend->optimize->package->C ABI->backends->export loop -- see `e8_cli/pipeline_fuzzer.py`).
2.  **SDK Core Dataclasses**:
    *   `ConstraintIR`, `State`, `Transition`, `MaskDescriptor`.
3.  **Pass interfaces**:
    *   `BasePass` API (`name()`, `version()`, `requires()`, `invalidates()`, `run(ir)`, `metrics()`).
4.  **C ABI Runtime Entrypoints**:
    *   `e8_load()`, `e8_destroy()`, `e8_step()`, `e8_verify()`, `e8_allowed_tokens()`, `e8_metadata()`.
    *   `e8_current_state()` (additive; returns the ExecutionBackend's current FSM state, -1 for an invalid handle).
5.  **Typed Error Hierarchy** (`e8_core/errors.py`, additive as of this audit):
    *   `E8Error` (base), `CompileError`, `FrontendError`, `ValidationError`, `OptimizationError`, `ArtifactError`, `BackendError`, `VerificationError`. Each multiply-inherits from the builtin exception type (`ValueError`/`RuntimeError`) it replaces, so existing `except ValueError`/`except RuntimeError` call sites remain valid.
6.  **Reference Oracle**:
    *   `e8_runtime.ReferenceRuntime` (`load`, `reset`, `step`, `verify_sequence`, `is_accepted`, `get_allowed_mask`, `capabilities`) and `AmbiguousTransitionError`.
7.  **Streaming Runtime** (additive as of this audit; the real implementation of what earlier planning documents named without building):
    *   `e8_runtime.StreamingRuntime` (`load`, `reset`, `feed`, `feed_sequence`, `capabilities`) and `e8_runtime.StreamStatus` (`EMPTY`, `VALID_PREFIX`, `ACCEPTED`, `REJECTED`).

## Semantic Versioning (SemVer) Rules

*   **Patch Bumps (x.y.Z)**: Bug fixes only. No API additions or modifications.
*   **Minor Bumps (x.Y.z)**: Additive public APIs only. Backward compatible.
*   **Major Bumps (X.y.z)**: Backward incompatible or breaking API changes. Requires migration utilities.
