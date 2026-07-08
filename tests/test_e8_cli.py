import pytest
import os
import sys
import json
from unittest.mock import patch
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_cli.main import main

@pytest.fixture
def temp_ir_file(tmp_path, boolean_ir) -> str:
    path = tmp_path / "boolean.ir.json"
    with open(path, "w", encoding="utf-8") as f:
        f.write(boolean_ir.to_json())
    return str(path)

@pytest.fixture
def boolean_ir() -> ConstraintIR:
    return ConstraintIR(
        version=1,
        metadata={"name": "json_boolean"},
        states=[
            State(id=0, is_accepting=False),
            State(id=1, is_accepting=False),
            State(id=2, is_accepting=False),
            State(id=3, is_accepting=False),
            State(id=4, is_accepting=True),
        ],
        transitions=[
            Transition(from_state=0, equivalence_class_id=0, to_state=1),
            Transition(from_state=1, equivalence_class_id=1, to_state=2),
            Transition(from_state=2, equivalence_class_id=2, to_state=3),
            Transition(from_state=3, equivalence_class_id=3, to_state=4),
        ],
        masks=[
            MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[116]), # 't'
            MaskDescriptor(equivalence_class_id=1, allowed_token_ids=[114]), # 'r'
            MaskDescriptor(equivalence_class_id=2, allowed_token_ids=[117]), # 'u'
            MaskDescriptor(equivalence_class_id=3, allowed_token_ids=[101]), # 'e'
        ]
    )

def test_cli_compile_and_inspect(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    report_path = tmp_path / "report.html"
    
    # 1. Test e8 compile with report
    test_args = ["e8", "compile", temp_ir_file, str(output_path), "--profile", "deterministic", "--report", str(report_path)]
    with patch.object(sys, "argv", test_args):
        main()
        
    assert os.path.exists(output_path)
    assert os.path.exists(report_path)
    out, _ = capsys.readouterr()
    assert "Compilation completed successfully." in out
    assert "Generating HTML optimization report:" in out
    
    # 2. Test e8 inspect
    test_args = ["e8", "inspect", str(output_path)]
    with patch.object(sys, "argv", test_args):
        main()
        
    out, _ = capsys.readouterr()
    assert "Magic Byte Header:   E8C\\x00" in out
    assert "Deterministic Build: True" in out
    assert "verification: full" in out

def test_cli_visualize(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    mermaid_path = tmp_path / "graph.mermaid"
    
    # Compile
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr()
    
    # Visualize to file
    test_args = ["e8", "visualize", str(output_path), "--format", "mermaid", "--output", str(mermaid_path)]
    with patch.object(sys, "argv", test_args):
        main()
        
    assert os.path.exists(mermaid_path)
    with open(mermaid_path, "r", encoding="utf-8") as f:
        content = f.read()
    assert "stateDiagram-v2" in content
    assert "0 --> 1" in content
    
    # Visualize to stdout
    test_args = ["e8", "visualize", str(output_path), "--format", "graphviz"]
    with patch.object(sys, "argv", test_args):
        main()
    out, _ = capsys.readouterr()
    assert "digraph G {" in out
    assert "0 -> 1" in out

def test_cli_verify_accepted_and_rejected(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    
    # Compile
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr() # clear buffers
    
    # 1. Verify valid sequence
    with patch.object(sys, "argv", ["e8", "verify", str(output_path), "116 114 117 101"]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out
    
    # 2. Verify invalid sequence (should exit with code 1)
    with patch.object(sys, "argv", ["e8", "verify", str(output_path), "116 114 117 99"]):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1
    out, _ = capsys.readouterr()
    assert "Verification Result: REJECTED" in out

def test_cli_explain(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    
    # Compile
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr()
    
    # Explain
    with patch.object(sys, "argv", ["e8", "explain", str(output_path)]):
        main()
    out, _ = capsys.readouterr()
    assert "FSM State Count:" in out
    assert "State Transitions:" in out
    assert "Class 0: [116]" in out

def test_cli_doctor(capsys):
    with patch.object(sys, "argv", ["e8", "doctor"]):
        main()
    out, _ = capsys.readouterr()
    assert "E8 Platform Doctor - System Diagnostics" in out
    assert "Python version:" in out
    assert "Status: Core compiler and runtime libraries loaded successfully." in out

def test_cli_fuzz(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    
    # Compile
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr()
    
    # Fuzz
    with patch.object(sys, "argv", ["e8", "fuzz", str(output_path), "--iterations", "50"]):
        main()
        
    out, _ = capsys.readouterr()
    assert "Fuzzing artifact:" in out
    assert "Passed iterations: 50" in out
    assert "Crashes detected:  0" in out

def test_cli_export(temp_ir_file, tmp_path, capsys):
    output_path = tmp_path / "boolean.e8c"
    cpp_out = tmp_path / "fsm.hpp"
    rust_out = tmp_path / "fsm.rs"
    ts_out = tmp_path / "fsm.ts"
    
    # Compile
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr()
    
    # C++ Export
    with patch.object(sys, "argv", ["e8", "export", str(output_path), str(cpp_out), "--format", "cpp"]):
        main()
    assert os.path.exists(cpp_out)
    with open(cpp_out, "r") as f:
        content = f.read()
    assert "namespace e8_automata" in content
    
    # Rust Export
    with patch.object(sys, "argv", ["e8", "export", str(output_path), str(rust_out), "--format", "rust"]):
        main()
    assert os.path.exists(rust_out)
    with open(rust_out, "r") as f:
        content = f.read()
    assert "pub struct ConstraintFsm" in content

    # TS Export
    with patch.object(sys, "argv", ["e8", "export", str(output_path), str(ts_out), "--format", "ts"]):
        main()
    assert os.path.exists(ts_out)
    with open(ts_out, "r") as f:
        content = f.read()
    assert "export interface Transition" in content

def test_cli_certify(tmp_path, capsys):
    plugin_src = tmp_path / "mock_plugin.py"
    with open(plugin_src, "w") as f:
        f.write("""
def capabilities():
    return {
        "minimum_sdk_version": "1.0",
        "supported_ir_version": "1"
    }
""")
    # Real documentation must be provided by the plugin author -- certify
    # must not fabricate it (see regression test below).
    with open(tmp_path / "README.md", "w") as f:
        f.write("# Mock Plugin\nA test plugin for certification.\n")

    # Certify
    with patch.object(sys, "argv", ["e8", "certify", str(plugin_src)]):
        main()

    out, _ = capsys.readouterr()
    assert "Running automated certification for plugin:" in out
    assert "[Certification Tier]:       Mechanically Certified" in out
    assert "Plugin certified successfully." in out


def test_cli_certify_fails_closed_when_documentation_missing(tmp_path, capsys):
    # Regression: run_certify used to silently *create* a fake README.md
    # when one was missing, then print "PASS: Documentation present." --
    # fabricating the evidence needed to pass its own check instead of
    # failing. It must now fail closed and must not write anything to disk.
    plugin_src = tmp_path / "undocumented_plugin.py"
    with open(plugin_src, "w") as f:
        f.write("""
def capabilities():
    return {"minimum_sdk_version": "1.0", "supported_ir_version": "1"}
""")

    with patch.object(sys, "argv", ["e8", "certify", str(plugin_src)]):
        with pytest.raises(SystemExit) as excinfo:
            main()
        assert excinfo.value.code == 1

    assert not os.path.exists(tmp_path / "README.md"), (
        "certify must not fabricate a README.md to make its own check pass"
    )

def test_cli_registry(capsys):
    # 1. Search
    with patch.object(sys, "argv", ["e8", "registry", "search", "boolean"]):
        main()
    out, _ = capsys.readouterr()
    assert "Searching E8 registries for: 'boolean'" in out
    assert "[json] json_boolean (v1.0)" in out
    
    # 2. Install
    with patch.object(sys, "argv", ["e8", "registry", "install", "invoice"]):
        main()
    out, _ = capsys.readouterr()
    assert "Installing package from E8 registry: 'invoice'" in out
    assert "Successfully installed constraint 'invoice'" in out
    assert "SHA-256 payload integrity check passed" not in out  # that check never ran; don't claim it did

def test_cli_new_capabilities_profile(tmp_path, capsys, temp_ir_file):
    # 1. Test e8 new
    with patch.object(sys, "argv", ["e8", "new", "plugin", "--output-dir", str(tmp_path)]):
        main()
    assert os.path.exists(tmp_path / "new_plugin.py")
    out, _ = capsys.readouterr()
    assert "Scaffolding template 'plugin'" in out

    # 2. Test e8 capabilities --json
    with patch.object(sys, "argv", ["e8", "capabilities", "--json"]):
        main()
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert "verification" in data
    
    # 3. Test e8 profile --json
    with patch.object(sys, "argv", ["e8", "profile", "--json"]):
        main()
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert "ValidationPass" in data

    # 4. Test e8 doctor --json
    with patch.object(sys, "argv", ["e8", "doctor", "--json"]):
        main()
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert "pytorch_version" in data

    # 5. Compile and test e8 inspect --json & e8 explain --json
    output_path = tmp_path / "boolean.e8c"
    with patch.object(sys, "argv", ["e8", "compile", temp_ir_file, str(output_path)]):
        main()
    capsys.readouterr()

    with patch.object(sys, "argv", ["e8", "inspect", str(output_path), "--json"]):
        main()
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert data["magic"] == "E8C\x00"

    with patch.object(sys, "argv", ["e8", "explain", str(output_path), "--json"]):
        main()
    out, _ = capsys.readouterr()
    data = json.loads(out)
    assert "state_count" in data

    # 6. Test e8 migrate (chained: v1 -> v2 -> v3)
    migrated_path = tmp_path / "boolean_v3.e8c"
    with patch.object(sys, "argv", ["e8", "migrate", str(output_path), str(migrated_path), "--target-version", "3"]):
        main()
    assert os.path.exists(migrated_path)
    out, _ = capsys.readouterr()
    assert "Chaining migrations: 2 -> 3" in out
    assert "Successfully saved migrated artifact" in out


def test_cli_compile_auto_detects_xsd_extension(tmp_path, capsys):
    xsd_path = tmp_path / "schema.xsd"
    with open(xsd_path, "w", encoding="utf-8") as f:
        f.write('{"element": "item", "type": "string"}')
    output_path = tmp_path / "item.e8c"

    with patch.object(sys, "argv", ["e8", "compile", str(xsd_path), str(output_path)]):
        main()

    out, _ = capsys.readouterr()
    assert "Compiling XML Schema frontend..." in out
    assert os.path.exists(output_path)

    with patch.object(sys, "argv", ["e8", "verify", str(output_path), " ".join(str(ord(c)) for c in "<item>hi</item>")]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out


def test_cli_compile_auto_detects_openapi_extension(tmp_path, capsys):
    doc = {
        "paths": {
            "/users": {
                "get": {
                    "responses": {
                        "200": {"content": {"application/json": {"schema": {"type": "boolean"}}}}
                    }
                }
            }
        }
    }
    openapi_path = tmp_path / "doc.openapi"
    with open(openapi_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc))
    output_path = tmp_path / "users.e8c"

    test_args = [
        "e8", "compile", str(openapi_path), str(output_path),
        "--openapi-path", "/users", "--openapi-method", "get", "--openapi-status", "200",
    ]
    with patch.object(sys, "argv", test_args):
        main()

    out, _ = capsys.readouterr()
    assert "Compiling OpenAPI frontend..." in out
    assert os.path.exists(output_path)

    with patch.object(sys, "argv", ["e8", "verify", str(output_path), " ".join(str(ord(c)) for c in "true")]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out


def test_cli_compile_openapi_without_path_flag_errors_cleanly(tmp_path):
    doc = {"paths": {"/users": {"get": {"responses": {"200": {"content": {"application/json": {"schema": {"type": "boolean"}}}}}}}}}
    openapi_path = tmp_path / "doc.openapi"
    with open(openapi_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(doc))
    output_path = tmp_path / "users.e8c"

    with patch.object(sys, "argv", ["e8", "compile", str(openapi_path), str(output_path)]):
        with pytest.raises(ValueError, match="--openapi-path is required"):
            main()


def test_cli_compile_auto_detects_ebnf_extension(tmp_path, capsys):
    ebnf_path = tmp_path / "grammar.ebnf"
    with open(ebnf_path, "w", encoding="utf-8") as f:
        f.write('digit = "0" | "1" | "2" ; number = digit, { digit } ;')
    output_path = tmp_path / "number.e8c"

    test_args = ["e8", "compile", str(ebnf_path), str(output_path), "--ebnf-start-rule", "number"]
    with patch.object(sys, "argv", test_args):
        main()

    out, _ = capsys.readouterr()
    assert "Compiling EBNF frontend..." in out
    assert os.path.exists(output_path)

    with patch.object(sys, "argv", ["e8", "verify", str(output_path), " ".join(str(ord(c)) for c in "120")]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out


def test_cli_compile_auto_detects_sql_extension(tmp_path, capsys):
    sql_path = tmp_path / "schema.sql"
    with open(sql_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"table": "users", "columns": ["id", "name"]}))
    output_path = tmp_path / "users.e8c"

    with patch.object(sys, "argv", ["e8", "compile", str(sql_path), str(output_path)]):
        main()

    out, _ = capsys.readouterr()
    assert "Compiling SQL frontend..." in out
    assert os.path.exists(output_path)

    query = "SELECT * FROM users"
    with patch.object(sys, "argv", ["e8", "verify", str(output_path), " ".join(str(ord(c)) for c in query)]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out


def test_cli_compile_auto_detects_graphql_extension(tmp_path, capsys):
    graphql_path = tmp_path / "schema.graphql"
    with open(graphql_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"fields": {"name": {"type": "scalar"}}}))
    output_path = tmp_path / "person.e8c"

    with patch.object(sys, "argv", ["e8", "compile", str(graphql_path), str(output_path)]):
        main()

    out, _ = capsys.readouterr()
    assert "Compiling GraphQL frontend..." in out
    assert os.path.exists(output_path)

    query = "{ name }"
    with patch.object(sys, "argv", ["e8", "verify", str(output_path), " ".join(str(ord(c)) for c in query)]):
        main()
    out, _ = capsys.readouterr()
    assert "Verification Result: ACCEPTED" in out

