import json
from typing import Dict, Any
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.regex_frontend import RegexFrontend
from e8_core.errors import FrontendError


class XMLSchemaFrontend:
    """
    Lowers a simple, structural XML schema description (a Python dict, not
    XSD's own XML syntax) into a Constraint IR, via the same strategy as
    JSONSchemaFrontend: compile to a regex string and reuse RegexFrontend
    for the actual NFA/DFA construction.

    Schema shape:
        {
            "element": "person",       # required: the tag name
            "type": "object",          # "object" | "string" | "integer" | "number" | "boolean"
            "attributes": {"id": "string"},   # optional: attr name -> simple type
            "children": {               # required if type == "object"
                "name": {"type": "string"},
                "age": {"type": "integer"},
            }
        }

    Known scope limits (documented, not silently mishandled):
        - No support for optional elements/attributes (minOccurs/maxOccurs),
          repeated elements, mixed content, namespaces, or attribute value
          enumerations. Every declared child is required, in declaration
          order -- the same limitation JSONSchemaFrontend has for
          "required"/property ordering.
        - Text content and attribute string values use the same permissive
          `[a-zA-Z0-9 ]*` pattern as JSONSchemaFrontend's default string type.
    """

    SUPPORTED_TYPES = {"object", "string", "integer", "number", "boolean"}
    SUPPORTED_SIMPLE_TYPES = {"string", "integer", "number", "boolean"}

    def __init__(self):
        self.regex_compiler = RegexFrontend()

    def _simple_type_regex(self, stype: str) -> str:
        if stype == "boolean":
            return "(true|false)"
        elif stype == "integer":
            return "(-?[0-9]+)"
        elif stype == "number":
            return "(-?[0-9]+(\\.[0-9]+)?)"
        elif stype == "string":
            return "[a-zA-Z0-9 ]*"
        raise FrontendError(
            f"Unsupported XML simple type: {stype!r}. Supported: {sorted(self.SUPPORTED_SIMPLE_TYPES)}."
        )

    def element_to_regex(self, schema: Dict[str, Any]) -> str:
        element = schema.get("element")
        if not element:
            raise FrontendError("XML schema entry is missing the required 'element' name.")

        stype = schema.get("type", "string")
        if stype not in self.SUPPORTED_TYPES:
            raise FrontendError(
                f"Unsupported XML element type: {stype!r}. Supported types: {sorted(self.SUPPORTED_TYPES)}. "
                f"'minOccurs/maxOccurs', repeated elements, mixed content, and namespaces are not yet implemented."
            )

        attributes = schema.get("attributes", {})
        attr_regex = ""
        for attr_name, attr_type in attributes.items():
            attr_regex += f' {attr_name}="{self._simple_type_regex(attr_type)}"'

        open_tag = f"<{element}{attr_regex}>"
        close_tag = f"</{element}>"

        if stype == "object":
            children = schema.get("children", {})
            if not children:
                return f"{open_tag}{close_tag}"
            child_regexes = []
            for child_name, child_schema in children.items():
                merged = dict(child_schema)
                merged["element"] = child_name
                child_regexes.append(self.element_to_regex(merged))
            return open_tag + "".join(child_regexes) + close_tag

        return f"{open_tag}{self._simple_type_regex(stype)}{close_tag}"

    def parse(self, schema_source: str) -> ConstraintIR:
        try:
            schema = json.loads(schema_source)
        except Exception as e:
            raise FrontendError(f"Failed to parse XML schema source: {e}")

        regex_pattern = self.element_to_regex(schema)
        ir = self.regex_compiler.parse(regex_pattern)
        ir.annotations["source_rule"] = f"xml_schema: {schema_source}"
        return ir
