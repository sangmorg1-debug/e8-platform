import json
from typing import Dict, Any, Optional
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_core.errors import FrontendError


class OpenAPIFrontend:
    """
    Compiles a constraint for one specific operation's request or response
    body out of a larger OpenAPI document, by navigating
    paths -> method -> requestBody/responses -> content -> application/json
    -> schema, then handing the extracted JSON Schema to JSONSchemaFrontend
    for the actual regex-composition/DFA construction.

    This frontend's own job is document navigation, not schema compilation
    -- it does not duplicate JSONSchemaFrontend's logic, and inherits its
    scope limits (no array/enum support, every property required, etc.)
    unchanged.

    Usage:
        OpenAPIFrontend().parse(openapi_doc_json, path="/users", method="get",
                                 status="200")             # response body
        OpenAPIFrontend().parse(openapi_doc_json, path="/users", method="post",
                                 request_body=True)        # request body

    Known scope limits:
        - Only `application/json` content is supported (no XML, form-data,
          multipart).
        - No support for `$ref` (OpenAPI's JSON Reference / component reuse)
          -- schemas must be inlined. No frontend in this repo resolves
          `$ref` yet.
        - No support for `allOf`/`oneOf`/`anyOf` schema composition.
    """

    def __init__(self):
        self.json_schema_compiler = JSONSchemaFrontend()

    def _get_operation(self, doc: Dict[str, Any], path: str, method: str) -> Dict[str, Any]:
        paths = doc.get("paths", {})
        if path not in paths:
            raise FrontendError(f"OpenAPI document has no path {path!r}. Known paths: {sorted(paths.keys())}.")
        path_item = paths[path]
        method_lower = method.lower()
        if method_lower not in path_item:
            raise FrontendError(
                f"Path {path!r} has no method {method!r}. Known methods: {sorted(path_item.keys())}."
            )
        return path_item[method_lower]

    def _extract_json_schema(self, content_holder: Dict[str, Any], context: str) -> Dict[str, Any]:
        content = content_holder.get("content", {})
        if "application/json" not in content:
            raise FrontendError(
                f"{context} has no 'application/json' content. Known content types: {sorted(content.keys())}. "
                f"Only application/json is supported."
            )
        media = content["application/json"]
        if "schema" not in media:
            raise FrontendError(f"{context}'s application/json content has no 'schema'.")
        schema = media["schema"]
        if "$ref" in schema:
            raise FrontendError(
                f"{context}'s schema uses '$ref' ({schema['$ref']!r}) -- $ref resolution is not supported. "
                f"Inline the schema instead."
            )
        return schema

    def extract_schema(
        self,
        doc: Dict[str, Any],
        path: str,
        method: str = "get",
        status: str = "200",
        request_body: bool = False,
    ) -> Dict[str, Any]:
        operation = self._get_operation(doc, path, method)

        if request_body:
            if "requestBody" not in operation:
                raise FrontendError(f"Operation {method.upper()} {path} has no 'requestBody'.")
            return self._extract_json_schema(
                operation["requestBody"], f"{method.upper()} {path} requestBody"
            )

        responses = operation.get("responses", {})
        if status not in responses:
            raise FrontendError(
                f"Operation {method.upper()} {path} has no response for status {status!r}. "
                f"Known statuses: {sorted(responses.keys())}."
            )
        return self._extract_json_schema(
            responses[status], f"{method.upper()} {path} response {status}"
        )

    def parse(
        self,
        openapi_source: str,
        path: str,
        method: str = "get",
        status: str = "200",
        request_body: bool = False,
    ) -> ConstraintIR:
        try:
            doc = json.loads(openapi_source)
        except Exception as e:
            raise FrontendError(f"Failed to parse OpenAPI document source: {e}")

        schema = self.extract_schema(doc, path, method, status, request_body)
        ir = self.json_schema_compiler.parse(json.dumps(schema))
        target = "requestBody" if request_body else f"response {status}"
        ir.annotations["source_rule"] = f"openapi: {method.upper()} {path} ({target})"
        return ir
