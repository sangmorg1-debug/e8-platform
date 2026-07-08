# RFC-0001: Constraint IR Overview & Philosophy

*   **Status**: Accepted
*   **Author**: Antigravity / Gemini Team
*   **Created**: 2026-07-06

## Introduction
This document serves as the high-level specification and design overview of the **Constraint Automaton IR**. It defines the core data model, operational invariants, and version compatibility rules for intermediate representations inside the E8 platform.

## Design Goals
1.  **Immutability**: Once compiled and optimized, the IR graph must not be modified by subsequent backends.
2.  **Determinism**: Every state transition is deterministic and transition tables are reproducible byte-for-byte.
3.  **Tokenizer Independence**: The state machine operates on abstract tokens and transition equivalence classes, separating vocabulary structures from compiler optimization rules.

## Semantic Invariants
All E8 frontends must lower grammars into Constraint IR structures satisfying the following:
*   A single starting state `state_id = 0`.
*   Deterministic state numbering with no gaps.
*   Zero unreachable accept states.
*   Explicit transition rules mapping equivalence classes rather than raw characters.
