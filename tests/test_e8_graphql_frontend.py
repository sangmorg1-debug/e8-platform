import json

import pytest

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import FrontendError
from e8_frontends.graphql_frontend import GraphQLFrontend
from e8_runtime.reference import ReferenceRuntime


def _compile_and_load(schema: dict):
    ir = GraphQLFrontend().parse(json.dumps(schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="graphql")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    rt = ReferenceRuntime()
    rt.load(reloaded_ir)
    return rt


def _verify(rt, text: str) -> bool:
    return rt.verify_sequence([ord(c) for c in text])


def test_flat_scalar_selection_set():
    rt = _compile_and_load({"fields": {"name": {"type": "scalar"}, "age": {"type": "scalar"}}})
    assert _verify(rt, "{ name age }") is True


def test_nested_object_selection_set():
    schema = {
        "fields": {
            "name": {"type": "scalar"},
            "address": {"type": "object", "fields": {"city": {"type": "scalar"}, "zip": {"type": "scalar"}}},
        }
    }
    rt = _compile_and_load(schema)
    assert _verify(rt, "{ name address { city zip } }") is True


def test_missing_field_rejected():
    schema = {"fields": {"name": {"type": "scalar"}, "age": {"type": "scalar"}}}
    rt = _compile_and_load(schema)
    assert _verify(rt, "{ name }") is False


def test_wrong_field_order_rejected():
    schema = {"fields": {"name": {"type": "scalar"}, "age": {"type": "scalar"}}}
    rt = _compile_and_load(schema)
    assert _verify(rt, "{ age name }") is False


def test_flattened_nested_object_rejected():
    schema = {
        "fields": {"address": {"type": "object", "fields": {"city": {"type": "scalar"}}}}
    }
    rt = _compile_and_load(schema)
    # Selecting the nested scalar directly without the object's braces must fail.
    assert _verify(rt, "{ city }") is False


def test_missing_fields_mapping_raises_frontend_error():
    with pytest.raises(FrontendError, match="missing the required non-empty 'fields'"):
        GraphQLFrontend().parse(json.dumps({}))


def test_object_field_without_nested_fields_raises_frontend_error():
    schema = {"fields": {"address": {"type": "object"}}}
    with pytest.raises(FrontendError, match="missing the required non-empty 'fields' mapping"):
        GraphQLFrontend().parse(json.dumps(schema))


def test_unsupported_field_type_raises_frontend_error():
    schema = {"fields": {"tags": {"type": "list"}}}
    with pytest.raises(FrontendError, match="Unsupported GraphQL field type"):
        GraphQLFrontend().parse(json.dumps(schema))


def test_malformed_json_source_raises_frontend_error():
    with pytest.raises(FrontendError, match="Failed to parse GraphQL schema source"):
        GraphQLFrontend().parse("not json")
