import json

import pytest

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import FrontendError
from e8_frontends.xml_schema_frontend import XMLSchemaFrontend
from e8_runtime.reference import ReferenceRuntime


def _compile_and_load(schema: dict):
    ir = XMLSchemaFrontend().parse(json.dumps(schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="xml_schema")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    rt = ReferenceRuntime()
    rt.load(reloaded_ir)
    return rt


def test_simple_string_element():
    rt = _compile_and_load({"element": "name", "type": "string"})
    assert rt.verify_sequence([ord(c) for c in "<name>bob</name>"]) is True


def test_simple_boolean_element_accepts_and_rejects():
    rt = _compile_and_load({"element": "active", "type": "boolean"})
    assert rt.verify_sequence([ord(c) for c in "<active>true</active>"]) is True
    assert rt.verify_sequence([ord(c) for c in "<active>maybe</active>"]) is False


def test_nested_object_with_children_in_order():
    schema = {
        "element": "person",
        "type": "object",
        "children": {
            "name": {"type": "string"},
            "age": {"type": "integer"},
        },
    }
    rt = _compile_and_load(schema)
    good = "<person><name>bob</name><age>30</age></person>"
    assert rt.verify_sequence([ord(c) for c in good]) is True
    # wrong child order must be rejected
    bad_order = "<person><age>30</age><name>bob</name></person>"
    assert rt.verify_sequence([ord(c) for c in bad_order]) is False


def test_attributes_are_matched():
    schema = {"element": "item", "type": "string", "attributes": {"id": "integer"}}
    rt = _compile_and_load(schema)
    assert rt.verify_sequence([ord(c) for c in '<item id="42">hi</item>']) is True
    assert rt.verify_sequence([ord(c) for c in '<item id="abc">hi</item>']) is False


def test_empty_object_element():
    schema = {"element": "empty", "type": "object"}
    rt = _compile_and_load(schema)
    assert rt.verify_sequence([ord(c) for c in "<empty></empty>"]) is True


def test_missing_element_name_raises_frontend_error():
    with pytest.raises(FrontendError, match="missing the required 'element' name"):
        XMLSchemaFrontend().parse(json.dumps({"type": "string"}))


def test_unsupported_type_raises_frontend_error():
    with pytest.raises(FrontendError, match="Unsupported XML element type"):
        XMLSchemaFrontend().parse(json.dumps({"element": "list", "type": "array"}))


def test_unsupported_attribute_type_raises_frontend_error():
    schema = {"element": "item", "type": "string", "attributes": {"id": "array"}}
    with pytest.raises(FrontendError, match="Unsupported XML simple type"):
        XMLSchemaFrontend().parse(json.dumps(schema))


def test_malformed_json_source_raises_frontend_error():
    with pytest.raises(FrontendError, match="Failed to parse XML schema source"):
        XMLSchemaFrontend().parse("not valid json")
