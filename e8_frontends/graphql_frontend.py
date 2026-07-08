import json
from typing import Dict, Any
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.regex_frontend import RegexFrontend
from e8_core.errors import FrontendError


class GraphQLFrontend:
    """
    Compiles a constrained GraphQL *query selection set* (not a full SDL
    type system) from a type schema description, via the same
    regex-composition strategy as JSONSchemaFrontend/XMLSchemaFrontend:
    build a regex string, hand it to RegexFrontend.

    Scope: this compiles the shape of a query's field selection --
    `{ field1 field2 nested { subField1 subField2 } }` -- not a GraphQL SDL
    document (no `type`/`interface`/`union`/`enum` declarations, no
    directives, no arguments, no fragments). That's a genuinely different,
    harder problem (SDL has constructs -- interfaces, unions, directives --
    that don't reduce to this kind of simple field-nesting) and is not
    attempted here.

    Schema shape:
        {
            "fields": {
                "name": {"type": "scalar"},
                "address": {"type": "object", "fields": {"city": {"type": "scalar"}}}
            }
        }

    Known scope limits (documented, not silently mishandled):
        - All declared fields are required and selected in declaration
          order -- arbitrary subsets/permutations/aliases are not supported
          (same limitation as JSONSchemaFrontend/XMLSchemaFrontend).
        - No arguments, directives, fragments, or variables.
        - Only `scalar` and `object` field types.
    """

    SUPPORTED_TYPES = {"scalar", "object"}

    def __init__(self):
        self.regex_compiler = RegexFrontend()

    def _field_regex(self, name: str, field_schema: Dict[str, Any]) -> str:
        ftype = field_schema.get("type", "scalar")
        if ftype == "scalar":
            return name
        elif ftype == "object":
            nested_fields = field_schema.get("fields")
            if not nested_fields:
                raise FrontendError(f"GraphQL object field {name!r} is missing the required non-empty 'fields' mapping.")
            return f"{name} {self._selection_set_regex(nested_fields)}"
        raise FrontendError(
            f"Unsupported GraphQL field type: {ftype!r} (field {name!r}). Supported types: {sorted(self.SUPPORTED_TYPES)}."
        )

    def _selection_set_regex(self, fields: Dict[str, Any]) -> str:
        field_regexes = [self._field_regex(name, schema) for name, schema in fields.items()]
        return "({ " + " ".join(field_regexes) + " })"

    def type_to_regex(self, schema: Dict[str, Any]) -> str:
        fields = schema.get("fields")
        if not fields:
            raise FrontendError("GraphQL schema is missing the required non-empty 'fields' mapping.")
        return self._selection_set_regex(fields)

    def parse(self, schema_source: str) -> ConstraintIR:
        try:
            schema = json.loads(schema_source)
        except Exception as e:
            raise FrontendError(f"Failed to parse GraphQL schema source: {e}")

        pattern = self.type_to_regex(schema)
        ir = self.regex_compiler.parse(pattern)
        ir.annotations["source_rule"] = f"graphql: {schema_source}"
        return ir
