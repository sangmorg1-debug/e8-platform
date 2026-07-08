import json

import pytest

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import FrontendError
from e8_frontends.openapi_frontend import OpenAPIFrontend
from e8_runtime.reference import ReferenceRuntime


def _doc():
    return {
        "paths": {
            "/users": {
                "get": {
                    "responses": {
                        "200": {
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "name": {"type": "string"},
                                            "active": {"type": "boolean"},
                                        },
                                    }
                                }
                            }
                        },
                        "404": {
                            "content": {
                                "application/json": {"schema": {"type": "boolean"}}
                            }
                        },
                    }
                },
                "post": {
                    "requestBody": {
                        "content": {"application/json": {"schema": {"type": "boolean"}}}
                    }
                },
            }
        }
    }


def _compile_and_load(**parse_kwargs):
    ir = OpenAPIFrontend().parse(json.dumps(_doc()), **parse_kwargs)
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="openapi")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    rt = ReferenceRuntime()
    rt.load(reloaded_ir)
    return rt


def test_response_body_schema_compiles_and_verifies():
    rt = _compile_and_load(path="/users", method="get", status="200")
    good = '{"name":"bob","active":true}'
    assert rt.verify_sequence([ord(c) for c in good]) is True


def test_alternate_status_code_selects_different_schema():
    rt = _compile_and_load(path="/users", method="get", status="404")
    assert rt.verify_sequence([ord(c) for c in "true"]) is True
    assert rt.verify_sequence([ord(c) for c in "false"]) is True


def test_request_body_schema():
    rt = _compile_and_load(path="/users", method="post", request_body=True)
    assert rt.verify_sequence([ord(c) for c in "true"]) is True


def test_unknown_path_raises_frontend_error():
    with pytest.raises(FrontendError, match="no path"):
        OpenAPIFrontend().parse(json.dumps(_doc()), path="/nope", method="get")


def test_unknown_method_raises_frontend_error():
    with pytest.raises(FrontendError, match="no method"):
        OpenAPIFrontend().parse(json.dumps(_doc()), path="/users", method="delete")


def test_unknown_status_raises_frontend_error():
    with pytest.raises(FrontendError, match="no response for status"):
        OpenAPIFrontend().parse(json.dumps(_doc()), path="/users", method="get", status="500")


def test_missing_request_body_raises_frontend_error():
    with pytest.raises(FrontendError, match="no 'requestBody'"):
        OpenAPIFrontend().parse(json.dumps(_doc()), path="/users", method="get", request_body=True)


def test_non_json_content_type_raises_frontend_error():
    doc = {
        "paths": {
            "/x": {"get": {"responses": {"200": {"content": {"text/plain": {"schema": {"type": "string"}}}}}}}
        }
    }
    with pytest.raises(FrontendError, match="no 'application/json' content"):
        OpenAPIFrontend().parse(json.dumps(doc), path="/x", method="get")


def test_ref_schema_raises_frontend_error():
    doc = {
        "paths": {
            "/x": {
                "get": {
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"$ref": "#/components/schemas/Foo"}}}}
                    }
                }
            }
        }
    }
    with pytest.raises(FrontendError, match="\\$ref"):
        OpenAPIFrontend().parse(json.dumps(doc), path="/x", method="get")


def test_malformed_json_source_raises_frontend_error():
    with pytest.raises(FrontendError, match="Failed to parse OpenAPI document source"):
        OpenAPIFrontend().parse("not json", path="/x", method="get")
