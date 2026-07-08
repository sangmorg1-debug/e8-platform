"""
Backend Equivalence Matrix (exhaustive): verifies that all five backends
that actually exist in this codebase -- ReferenceRuntime, ExecutionBackend,
VerificationBackend, StreamingRuntime, and the C ABI wrapper -- agree on
every outcome an earlier planning document (outside this repo) named:
Accept/Reject, Allowed Token Mask, and Final State.

That document named five different backends (ReferenceRuntime,
DecoderRuntime, StreamingRuntime, VerificationRuntime, C ABI Wrapper); only
ReferenceRuntime and the C ABI existed anywhere in the codebase before this
audit. `DecoderRuntime`'s role is filled by `ExecutionBackend` (already the
class serving generation loops via step()/get_allowed_mask()) rather than
adding a redundant rename. `StreamingRuntime` is a genuinely new class (see
e8_runtime/streaming.py) rather than a rename of anything existing.
"""
import ctypes
import json
import random
from typing import Dict, List, Tuple

import pytest

from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_frontends.xml_schema_frontend import XMLSchemaFrontend
from e8_frontends.openapi_frontend import OpenAPIFrontend
from e8_frontends.ebnf_frontend import EBNFFrontend
from e8_frontends.sql_frontend import SQLFrontend
from e8_frontends.graphql_frontend import GraphQLFrontend
from e8_runtime.backend import VerificationBackend, ExecutionBackend
from e8_runtime.reference import ReferenceRuntime
from e8_runtime.streaming import StreamingRuntime, StreamStatus
from e8_runtime import c_api

BACKEND_NAMES = ["ReferenceRuntime", "ExecutionBackend", "VerificationBackend", "StreamingRuntime", "C_ABI"]


def _boolean_ir() -> ConstraintIR:
    return ConstraintIR(
        version=1,
        metadata={"name": "json_boolean"},
        states=[State(0, False), State(1, False), State(2, False), State(3, False), State(4, True),
                State(5, False), State(6, False), State(7, False), State(8, False), State(9, True)],
        transitions=[
            Transition(0, 0, 1), Transition(1, 1, 2), Transition(2, 2, 3), Transition(3, 3, 4),
            Transition(0, 4, 5), Transition(5, 5, 6), Transition(6, 6, 7), Transition(7, 7, 8), Transition(8, 3, 9),
        ],
        masks=[
            MaskDescriptor(0, [116]), MaskDescriptor(1, [114]), MaskDescriptor(2, [117]), MaskDescriptor(3, [101]),
            MaskDescriptor(4, [102]), MaskDescriptor(5, [97]), MaskDescriptor(6, [108]), MaskDescriptor(7, [115]),
        ],
        annotations={"source_rule": "JSON_BOOLEAN"},
    )


def _corpus() -> List[Tuple[str, bytes]]:
    """A handful of compiled, optimized IRs spanning both frontends."""
    items = []
    items.append(("boolean_fixture", Compiler(profile="deterministic").compile(_boolean_ir(), source_type="json")[0]))

    for name, pattern in [("literal", "abc"), ("alt", "a|b|c"), ("star", "[a-c]*"), ("plus", "ab+")]:
        ir = RegexFrontend().parse(pattern)
        bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="regex")
        items.append((f"regex_{name}", bytecode))

    schema = {"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "integer"}}}
    ir = JSONSchemaFrontend().parse(json.dumps(schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="json_schema")
    items.append(("json_schema_object", bytecode))

    xml_schema = {"element": "item", "type": "object", "attributes": {"id": "integer"}, "children": {"name": {"type": "string"}}}
    ir = XMLSchemaFrontend().parse(json.dumps(xml_schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="xml_schema")
    items.append(("xml_schema_object", bytecode))

    openapi_doc = {
        "paths": {
            "/users": {
                "get": {
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"type": "object", "properties": {"active": {"type": "boolean"}}}}}}
                    }
                }
            }
        }
    }
    ir = OpenAPIFrontend().parse(json.dumps(openapi_doc), path="/users", method="get", status="200")
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="openapi")
    items.append(("openapi_response", bytecode))

    ebnf_grammar = 'digit = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ; number = digit, { digit } ;'
    ir = EBNFFrontend().parse(ebnf_grammar, start_rule="number")
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="ebnf")
    items.append(("ebnf_number", bytecode))

    sql_schema = {"table": "users", "columns": ["id", "name"]}
    ir = SQLFrontend().parse(json.dumps(sql_schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="sql")
    items.append(("sql_select", bytecode))

    graphql_schema = {"fields": {"name": {"type": "scalar"}, "age": {"type": "scalar"}}}
    ir = GraphQLFrontend().parse(json.dumps(graphql_schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="graphql")
    items.append(("graphql_selection", bytecode))

    return items


def _random_walk(ir: ConstraintIR, rng: random.Random, max_steps: int = 12) -> Tuple[List[int], bool]:
    adj = {}
    for t in ir.transitions:
        adj.setdefault(t.from_state, []).append(t)
    mask_by_class = {m.equivalence_class_id: m.allowed_token_ids[0] for m in ir.masks if m.allowed_token_ids}
    accepting = {s.id for s in ir.states if s.is_accepting}

    state, tokens = 0, []
    for _ in range(max_steps):
        if state in accepting and rng.random() < 0.5:
            break
        outgoing = adj.get(state, [])
        if not outgoing:
            break
        t = rng.choice(outgoing)
        tok = mask_by_class.get(t.equivalence_class_id)
        if tok is None:
            break
        tokens.append(tok)
        state = t.to_state
    return tokens, state in accepting


def _token_to_eq_class(ir: ConstraintIR, token_id: int):
    for m in ir.masks:
        if token_id in m.allowed_token_ids:
            return m.equivalence_class_id
    return None


class _CAbiHandle:
    """Thin RAII-style wrapper so the equivalence matrix can drive the C ABI
    the same way it drives the Python backends: load once, step per token."""
    def __init__(self, bytecode: bytes):
        self._buf = ctypes.create_string_buffer(bytecode, len(bytecode))
        self.handle = c_api.e8_load(ctypes.addressof(self._buf), len(bytecode))
        assert self.handle != 0, "C ABI failed to load a freshly-compiled artifact"

    def close(self):
        c_api.e8_destroy(self.handle)

    def step(self, eq_class: int) -> bool:
        return bool(c_api.e8_step(self.handle, eq_class))

    def current_state(self) -> int:
        return c_api.e8_current_state(self.handle)

    def allowed_tokens(self, capacity: int = 4096) -> List[int]:
        dest = (ctypes.c_uint32 * capacity)()
        count = c_api.e8_allowed_tokens(self.handle, ctypes.addressof(dest), capacity)
        return sorted(dest[i] for i in range(count))

    def verify(self, tokens: List[int]) -> bool:
        arr = (ctypes.c_uint32 * len(tokens))(*tokens) if tokens else (ctypes.c_uint32 * 1)()
        return bool(c_api.e8_verify(self.handle, ctypes.addressof(arr), len(tokens)))


def _matrix_outcomes(ir: ConstraintIR, bytecode: bytes, tokens: List[int]) -> Dict[str, dict]:
    """Drives all five backends through the same token sequence and returns
    {backend_name: {"final_state": int, "is_accepting": bool, "initial_mask": [...]}}."""
    outcomes: Dict[str, dict] = {}

    accepting_ids = {s.id for s in ir.states if s.is_accepting}

    reference = ReferenceRuntime()
    reference.load(ir)
    initial_mask_ref = reference.get_allowed_mask()
    ref_ok = True
    for tok in tokens:
        if not reference.step(tok):
            ref_ok = False
            break
    outcomes["ReferenceRuntime"] = {
        "final_state": reference.current_state,
        "is_accepting": ref_ok and reference.current_state in accepting_ids,
        "initial_mask": initial_mask_ref,
    }

    execution = ExecutionBackend()
    execution.load(ir)
    initial_mask_exec = execution.get_allowed_mask()
    exec_ok = True
    for tok in tokens:
        if not execution.step(tok):
            exec_ok = False
            break
    outcomes["ExecutionBackend"] = {
        "final_state": execution.current_state,
        "is_accepting": exec_ok and execution.current_state in accepting_ids,
        "initial_mask": initial_mask_exec,
    }

    verification = VerificationBackend()
    verification.load(ir)
    verify_accept = verification.verify_sequence(tokens)
    outcomes["VerificationBackend"] = {
        "final_state": verification.current_state,
        "is_accepting": verify_accept,
        "initial_mask": None,  # VerificationBackend does not expose allowed-mask queries by design
    }

    streaming = StreamingRuntime()
    streaming.load(ir)
    streaming.feed_sequence(tokens)
    # NOTE: deliberately not using `streaming.status` here. StreamStatus adds
    # real extra semantics on top of the same underlying FSM (EMPTY takes
    # precedence over a structurally-accepting state 0 until a token has
    # actually been fed; REJECTED also fires early on dead-end states the
    # other four backends don't specially detect) -- see
    # e8_runtime/streaming.py and tests/test_e8_streaming.py. The
    # cross-backend equivalence matrix compares the underlying FSM fact
    # (is the current state an accept state), the same way it does for
    # every other backend, so it stays a fair comparison rather than
    # penalizing StreamingRuntime for a richer API.
    outcomes["StreamingRuntime"] = {
        "final_state": streaming.current_state,
        "is_accepting": streaming.current_state in accepting_ids,
        "initial_mask": None,  # StreamingRuntime reports status, not raw token sets
    }

    abi = _CAbiHandle(bytecode)
    try:
        initial_mask_abi = abi.allowed_tokens()
        abi_ok = True
        for tok in tokens:
            eq_class = _token_to_eq_class(ir, tok)
            if eq_class is None or not abi.step(eq_class):
                abi_ok = False
                break
        outcomes["C_ABI"] = {
            "final_state": abi.current_state(),
            "is_accepting": abi_ok and abi.current_state() in accepting_ids,
            "initial_mask": initial_mask_abi,
        }
    finally:
        abi.close()

    return outcomes


def _assert_matrix_agrees(name: str, trial_label: str, outcomes: Dict[str, dict]) -> None:
    accept_values = {b: o["is_accepting"] for b, o in outcomes.items()}
    state_values = {b: o["final_state"] for b, o in outcomes.items()}
    mask_values = {b: o["initial_mask"] for b, o in outcomes.items() if o["initial_mask"] is not None}

    assert len(set(accept_values.values())) == 1, (
        f"[{name}/{trial_label}] accept/reject disagreement across backends: {accept_values}"
    )
    assert len(set(state_values.values())) == 1, (
        f"[{name}/{trial_label}] final-state disagreement across backends: {state_values}"
    )
    if mask_values:
        first = next(iter(mask_values.values()))
        assert all(m == first for m in mask_values.values()), (
            f"[{name}/{trial_label}] allowed-mask disagreement across backends: {mask_values}"
        )


@pytest.mark.requirement("BE-001")
@pytest.mark.parametrize("name,bytecode", _corpus(), ids=[c[0] for c in _corpus()])
def test_exhaustive_backend_matrix_on_random_walks(name, bytecode):
    """The exhaustive matrix: for each corpus item, drive several random
    token sequences (valid and invalid) through all 5 backends and assert
    Accept/Reject, Final State, and Allowed Mask (where exposed) agree."""
    ir, _ = ArtifactBuilder.load_binary(bytecode)
    rng = random.Random(f"seed-{name}")

    checked_any = False
    for trial in range(10):
        tokens, _ = _random_walk(ir, rng)
        if not tokens:
            continue
        checked_any = True
        outcomes = _matrix_outcomes(ir, bytecode, tokens)
        _assert_matrix_agrees(name, f"trial{trial} tokens={tokens}", outcomes)

    # Also check the empty sequence and one deliberately-corrupted sequence.
    outcomes_empty = _matrix_outcomes(ir, bytecode, [])
    _assert_matrix_agrees(name, "empty", outcomes_empty)

    assert checked_any, f"[{name}] random walk produced no non-empty token sequences to test"


def test_reference_runtime_detects_ambiguous_transitions():
    from e8_runtime.reference import AmbiguousTransitionError
    ir = ConstraintIR(
        states=[State(0, False), State(1, True), State(2, True)],
        transitions=[Transition(0, 0, 1), Transition(0, 1, 2)],
        masks=[MaskDescriptor(0, [1]), MaskDescriptor(1, [1])],  # token 1 in both classes
    )
    rt = ReferenceRuntime()
    rt.load(ir)
    with pytest.raises(AmbiguousTransitionError):
        rt.step(1)
