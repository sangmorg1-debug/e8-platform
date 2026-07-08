import json
from typing import Dict, Any
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.regex_frontend import RegexFrontend
from e8_core.errors import FrontendError

class JSONSchemaFrontend:
    def __init__(self):
        self.regex_compiler = RegexFrontend()

    SUPPORTED_TYPES = {"boolean", "integer", "number", "string", "object"}

    def schema_to_regex(self, schema: Dict[str, Any]) -> str:
        # Recursively converts standard JSON Schema specifications into regular expression strings.
        stype = schema.get("type")

        if stype == "boolean":
            return "(true|false)"

        elif stype == "integer":
            return "(-?[0-9]+)"

        elif stype == "number":
            return "(-?[0-9]+(\\.[0-9]+)?)"

        elif stype == "string":
            pattern = schema.get("pattern")
            if pattern:
                # Wrap pattern in quotes
                return f'("{pattern}")'
            # Fallback to general printable characters inside quotes
            return '("[a-zA-Z0-9 ]*")'

        elif stype == "object":
            properties = schema.get("properties", {})
            if not properties:
                return "(\\{\\s*\\})"

            # NOTE: every declared property is currently treated as required and
            # emitted in declaration order. "required" (making a property optional),
            # "additionalProperties", array/enum composition, and property reordering
            # are not yet supported -- see docs/compatibility.md.
            prop_regexes = []
            for k, val in properties.items():
                val_regex = self.schema_to_regex(val)
                # Escaping braces and quotes for JSON keys/values
                prop_regexes.append(f'\\s*"{k}"\\s*:\\s*{val_regex}')

            # Join properties with comma
            delimited = ",\\s*".join(prop_regexes)
            return f"(\\{{\\s*{delimited}\\s*\\}})"

        raise FrontendError(
            f"Unsupported JSON Schema type: {stype!r}. "
            f"Supported types are: {sorted(self.SUPPORTED_TYPES)}. "
            f"'array', 'enum', and 'null' are not yet implemented."
        )

    def parse(self, schema_source: str) -> ConstraintIR:
        try:
            schema = json.loads(schema_source)
        except Exception as e:
            raise FrontendError(f"Failed to parse JSON Schema source: {e}")
            
        regex_pattern = self.schema_to_regex(schema)
        ir = self.regex_compiler.parse(regex_pattern)
        ir.annotations["source_rule"] = f"json_schema: {schema_source}"
        return ir
