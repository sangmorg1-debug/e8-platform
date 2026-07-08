# RFC-0002: E8 Vertical Slice Specification (v0.1 Sample)

*   **Status**: Proposed
*   **Author**: Antigravity / Gemini Team
*   **Created**: 2026-07-06

## Introduction
This document defines a concrete v0.1 sample program, artifact manifest, and execution trace to validate the core compilation pipeline.

---

## 1. Constraint IR Sample (`e8-spec/corpus/json_boolean.ir.json`)
A simple DFA validating JSON boolean values (`true` or `false`):

```json
{
  "version": 1,
  "metadata": {
    "name": "json_boolean"
  },
  "states": [
    { "id": 0, "is_accepting": false },
    { "id": 1, "is_accepting": false },
    { "id": 2, "is_accepting": false },
    { "id": 3, "is_accepting": false },
    { "id": 4, "is_accepting": true },
    { "id": 5, "is_accepting": false },
    { "id": 6, "is_accepting": false },
    { "id": 7, "is_accepting": false },
    { "id": 8, "is_accepting": false },
    { "id": 9, "is_accepting": true }
  ],
  "transitions": [
    { "from_state": 0, "equivalence_class_id": 0, "to_state": 1 },
    { "from_state": 1, "equivalence_class_id": 1, "to_state": 2 },
    { "from_state": 2, "equivalence_class_id": 2, "to_state": 3 },
    { "from_state": 3, "equivalence_class_id": 3, "to_state": 4 },
    { "from_state": 0, "equivalence_class_id": 4, "to_state": 5 },
    { "from_state": 5, "equivalence_class_id": 5, "to_state": 6 },
    { "from_state": 6, "equivalence_class_id": 6, "to_state": 7 },
    { "from_state": 7, "equivalence_class_id": 7, "to_state": 8 },
    { "from_state": 8, "equivalence_class_id": 3, "to_state": 9 }
  ],
  "masks": [
    { "equivalence_class_id": 0, "allowed_token_ids": [116] },
    { "equivalence_class_id": 1, "allowed_token_ids": [114] },
    { "equivalence_class_id": 2, "allowed_token_ids": [117] },
    { "equivalence_class_id": 3, "allowed_token_ids": [101] },
    { "equivalence_class_id": 4, "allowed_token_ids": [102] },
    { "equivalence_class_id": 5, "allowed_token_ids": [97] },
    { "equivalence_class_id": 6, "allowed_token_ids": [108] },
    { "equivalence_class_id": 7, "allowed_token_ids": [115] }
  ],
  "annotations": {
    "source_rule": "JSON_BOOLEAN"
  }
}
```

---

## 2. Artifact Manifest Sample (`e8-spec/corpus/json_boolean.e8c.json`)
The compiled representation with packed matrices and determinism metadata:

```json
{
  "magic": "E8C\u0000",
  "artifact_version": 1,
  "ir_version": 1,
  "compiler_version": "0.1.0",
  "optimizer_profile": "deterministic",
  "optimization_passes": [
    "Canonicalize",
    "Reachability"
  ],
  "source_grammar_type": "json",
  "capabilities": {
    "generation": "full",
    "verification": "full",
    "streaming": "full",
    "batching": "partial"
  },
  "layout": {
    "state_table_offset": 64,
    "state_table_length": 80,
    "mask_table_offset": 144,
    "mask_table_length": 256
  },
  "checksum": "d57b168e3a2e37976e5d28b17173e659bc1a172a1e4a3c659bc1a172a1e4a3c65",
  "build_fingerprint": "fingerprint_v0.1_deterministic_json_boolean",
  "determinism": {
    "bytecode_stable": true,
    "execution_deterministic": true
  }
}
```

---

## 3. Execution Trace Sample (`e8-spec/corpus/json_boolean.trace.json`)
Standardized debugging trace for validation diagnostics:

```json
{
  "trace_version": 1,
  "artifact_checksum": "d57b168e3a2e37976e5d28b17173e659bc1a172a1e4a3c659bc1a172a1e4a3c65",
  "steps": [
    {
      "step_index": 0,
      "current_state": 0,
      "token_received": 116,
      "token_decoded": "t",
      "equivalence_class_id": 0,
      "next_state": 1,
      "action": "transition"
    },
    {
      "step_index": 1,
      "current_state": 1,
      "token_received": 114,
      "token_decoded": "r",
      "equivalence_class_id": 1,
      "next_state": 2,
      "action": "transition"
    },
    {
      "step_index": 2,
      "current_state": 2,
      "token_received": 117,
      "token_decoded": "u",
      "equivalence_class_id": 2,
      "next_state": 3,
      "action": "transition"
    },
    {
      "step_index": 3,
      "current_state": 3,
      "token_received": 101,
      "token_decoded": "e",
      "equivalence_class_id": 3,
      "next_state": 4,
      "action": "accept"
    }
  ]
}
```
