import json
from typing import Dict, Any, List
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.regex_frontend import RegexFrontend
from e8_core.errors import FrontendError


class SQLFrontend:
    """
    Compiles a constrained `SELECT ... FROM ... [WHERE ...]` grammar from a
    table schema description, via the same regex-composition strategy as
    JSONSchemaFrontend/XMLSchemaFrontend: build a regex string, hand it to
    RegexFrontend.

    Schema shape:
        {
            "table": "users",
            "columns": ["id", "name", "email"]
        }

    Grammar generated (informally):
        SELECT (* | col1, col2, ..., colN) FROM users [WHERE col = value]

    Known scope limits (documented, not silently mishandled):
        - The SELECT column list is either `*` or the *entire* declared
          column list in declaration order -- arbitrary subsets/permutations
          of columns are not supported (same "every field required, in
          order" limitation as JSONSchemaFrontend's object properties).
        - Only a single optional `WHERE <column> = <value>` clause is
          supported (one equality comparison; no AND/OR, no other operators,
          no JOIN, no ORDER BY/GROUP BY/LIMIT).
        - `<value>` matches `[a-zA-Z0-9]+` (unquoted alphanumeric) --
          no string-literal quoting/escaping.
    """

    def __init__(self):
        self.regex_compiler = RegexFrontend()

    def _column_alternation(self, columns: List[str]) -> str:
        return "(" + "|".join(columns) + ")"

    def table_to_regex(self, schema: Dict[str, Any]) -> str:
        table = schema.get("table")
        if not table:
            raise FrontendError("SQL schema is missing the required 'table' name.")
        columns = schema.get("columns")
        if not columns:
            raise FrontendError("SQL schema is missing the required non-empty 'columns' list.")

        full_column_list = ", ?".join(columns)
        select_targets = f"(\\*|{full_column_list})"

        where_column = self._column_alternation(columns)
        where_clause = f"( WHERE {where_column} = [a-zA-Z0-9]+)?"

        return f"SELECT {select_targets} FROM {table}{where_clause}"

    def parse(self, schema_source: str) -> ConstraintIR:
        try:
            schema = json.loads(schema_source)
        except Exception as e:
            raise FrontendError(f"Failed to parse SQL schema source: {e}")

        pattern = self.table_to_regex(schema)
        ir = self.regex_compiler.parse(pattern)
        ir.annotations["source_rule"] = f"sql: {schema_source}"
        return ir
