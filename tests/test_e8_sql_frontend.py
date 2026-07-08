import json

import pytest

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import FrontendError
from e8_frontends.sql_frontend import SQLFrontend
from e8_runtime.reference import ReferenceRuntime


def _compile_and_load(schema: dict):
    ir = SQLFrontend().parse(json.dumps(schema))
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="sql")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    rt = ReferenceRuntime()
    rt.load(reloaded_ir)
    return rt


def _schema():
    return {"table": "users", "columns": ["id", "name", "email"]}


def _verify(rt, text: str) -> bool:
    return rt.verify_sequence([ord(c) for c in text])


def test_select_star_accepted():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT * FROM users") is True


def test_select_full_column_list_accepted():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT id, name, email FROM users") is True
    assert _verify(rt, "SELECT id,name,email FROM users") is True


def test_select_partial_column_subset_rejected():
    # Documented scope limit: arbitrary subsets/permutations aren't supported.
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT id, name FROM users") is False
    assert _verify(rt, "SELECT name, id, email FROM users") is False


def test_wrong_table_rejected():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT * FROM posts") is False


def test_unknown_column_rejected():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT bogus FROM users") is False


def test_where_clause_with_known_column_accepted():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT * FROM users WHERE id = 42") is True
    assert _verify(rt, "SELECT * FROM users WHERE name = bob") is True


def test_where_clause_with_unknown_column_rejected():
    rt = _compile_and_load(_schema())
    assert _verify(rt, "SELECT * FROM users WHERE bogus = 1") is False


def test_missing_table_raises_frontend_error():
    with pytest.raises(FrontendError, match="missing the required 'table' name"):
        SQLFrontend().parse(json.dumps({"columns": ["id"]}))


def test_missing_columns_raises_frontend_error():
    with pytest.raises(FrontendError, match="missing the required non-empty 'columns'"):
        SQLFrontend().parse(json.dumps({"table": "users", "columns": []}))


def test_malformed_json_source_raises_frontend_error():
    with pytest.raises(FrontendError, match="Failed to parse SQL schema source"):
        SQLFrontend().parse("not json")
