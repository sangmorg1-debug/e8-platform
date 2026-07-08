# E8 Architecture Constitution

This document acts as the governing constitution for the E8 compiler and execution runtime platform. All changes must align with these core principles.

## Core Architectural Principles

1.  **Backend Independence**: The Constraint IR is the central product and optimization boundary of the platform. It must remain decoupled from specific execution runtimes and frontends.
2.  **Stateless Decoupled Execution**: Runtimes must execute Constraint IR graphs statelessly without knowledge of the source grammar format (JSON/Regex).
3.  **Strict Research Isolation**: Production modules (`e8_core`, `e8_runtime`, etc.) must never depend on or import from research tracks (`research/`). Experimental code remains strictly isolated.
4.  **Optimization Equivalence**: Every optimization pass must preserve language acceptance:
    *   `accept(before) == accept(after)`
    *   `reject(before) == reject(after)`
5.  **Strict Determinism Policy**: Deterministic compilation mode (`-Od`) guarantees identical output bytes for identical source inputs, compiler version, optimization level, pass registry, and configuration. Optional provenance fields (Git hashes, timestamps) are excluded from the deterministic payload hash.

## Document Classification

*   **Normative**: Core specifications determining compliance. E.g. `ConstraintIR.md`, `E8C_Format.md`, `Plugin_API.md`.
*   **Informative**: Supporting documents, tutorials, reference implementations, and guides. E.g. `Architecture.md`, `Examples/`, `cookbooks/`.

## Allowed & Prohibited Extension Boundaries

### Supported Extension Points (Allowed)
*   ✓ Custom frontends compiling to Constraint IR.
*   ✓ Custom optimization passes implementing the frozen `BasePass` interface.
*   ✓ Custom edge exporters (translating IR to static code blocks).
*   ✓ Custom execution backends.

### Unsupported Operations (Prohibited)
*   ✗ Modifying Constraint IR structures inside the backend execution loop.
*   ✗ Modifying compiled `.e8c` packages after packaging.
