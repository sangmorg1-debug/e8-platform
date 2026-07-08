import sys
import os
import json
import torch
from typing import List, Optional
from e8_core.constraint_ir import ConstraintIR
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.visualizer import to_mermaid, to_graphviz, generate_html_report
from e8_runtime.backend import VerificationBackend

def run_compile(input_path: str, output_path: str, profile: str = "balanced", report_path: str = None,
                 openapi_path: Optional[str] = None, openapi_method: str = "get",
                 openapi_status: str = "200", openapi_request_body: bool = False,
                 ebnf_start_rule: Optional[str] = None) -> None:
    # If input_path is e8.toml, we load it
    if input_path.endswith(".toml"):
        import tomllib
        print(f"Loading compiler manifest: {input_path}")
        with open(input_path, "rb") as f:
            config = tomllib.load(f)
        profile = config.get("compiler", {}).get("profile", profile)
        
        ir_file = os.path.join(os.path.dirname(input_path), "schema.json")
        if os.path.exists(ir_file):
            with open(ir_file, "r", encoding="utf-8") as f:
                ir = ConstraintIR.from_json(f.read())
        else:
            # Inline fallback constraint IR (boolean true/false)
            from e8_core.constraint_ir import State, Transition, MaskDescriptor
            ir = ConstraintIR(
                version=1,
                metadata={"name": "json_boolean"},
                states=[
                    State(id=0, is_accepting=False),
                    State(id=1, is_accepting=True),
                ],
                transitions=[
                    Transition(from_state=0, equivalence_class_id=0, to_state=1)
                ],
                masks=[
                    MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[116])
                ]
            )
    else:
        print(f"Loading input source from: {input_path}")
        with open(input_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
            
        from e8_frontends import RegexFrontend, JSONSchemaFrontend, XMLSchemaFrontend, OpenAPIFrontend, EBNFFrontend, SQLFrontend, GraphQLFrontend

        if input_path.endswith(".openapi"):
            print("Compiling OpenAPI frontend...")
            if not openapi_path:
                raise ValueError("--openapi-path is required when compiling a .openapi document.")
            frontend = OpenAPIFrontend()
            ir = frontend.parse(
                content, path=openapi_path, method=openapi_method,
                status=openapi_status, request_body=openapi_request_body,
            )
            source_type = "openapi"
        elif input_path.endswith(".json"):
            try:
                data = json.loads(content)
                if "states" in data and "transitions" in data:
                    ir = ConstraintIR.from_json(content)
                    source_type = "ir"
                else:
                    print("Compiling JSON Schema frontend...")
                    frontend = JSONSchemaFrontend()
                    ir = frontend.parse(content)
                    source_type = "json_schema"
            except Exception:
                print("Compiling JSON Schema frontend...")
                frontend = JSONSchemaFrontend()
                ir = frontend.parse(content)
                source_type = "json_schema"
        elif input_path.endswith(".regex") or input_path.endswith(".txt"):
            print("Compiling Regex frontend...")
            frontend = RegexFrontend()
            ir = frontend.parse(content)
            source_type = "regex"
        elif input_path.endswith(".xsd"):
            print("Compiling XML Schema frontend...")
            frontend = XMLSchemaFrontend()
            ir = frontend.parse(content)
            source_type = "xml_schema"
        elif input_path.endswith(".ebnf"):
            print("Compiling EBNF frontend...")
            frontend = EBNFFrontend()
            ir = frontend.parse(content, start_rule=ebnf_start_rule)
            source_type = "ebnf"
        elif input_path.endswith(".sql"):
            print("Compiling SQL frontend...")
            frontend = SQLFrontend()
            ir = frontend.parse(content)
            source_type = "sql"
        elif input_path.endswith(".graphql"):
            print("Compiling GraphQL frontend...")
            frontend = GraphQLFrontend()
            ir = frontend.parse(content)
            source_type = "graphql"
        else:
            ir = ConstraintIR.from_json(content)
            source_type = ir.metadata.get("source_type", "json")
        
    compiler = Compiler(profile=profile)
    print(f"Compiling with profile: {profile}")
    bytecode, manifest = compiler.compile(ir, source_type=source_type)
    
    print(f"Writing compiled .e8c artifact to: {output_path}")
    with open(output_path, "wb") as f:
        f.write(bytecode)
        
    print("Compilation completed successfully.")
    
    if report_path:
        print(f"Generating HTML optimization report: {report_path}")
        generate_html_report(compiler.pass_statistics, report_path)

def run_inspect(artifact_path: str, as_json: bool = False) -> None:
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, metadata = ArtifactBuilder.load_binary(bytecode)
    
    data = {
        "magic": "E8C\x00",
        "ir_version": ir.version,
        "artifact_version": metadata.get("artifact_version", 1),
        "compiler_version": metadata.get("compiler_version"),
        "optimizer_profile": metadata.get("optimizer_profile"),
        "optimization_passes": metadata.get("optimization_passes", []),
        "source_grammar_type": metadata.get("source_grammar_type"),
        "checksum": metadata.get("checksum"),
        "build_fingerprint": metadata.get("build_fingerprint"),
        "deterministic": metadata.get("determinism", {}).get("bytecode_stable", False),
        "states_count": len(ir.states),
        "transitions_count": len(ir.transitions),
        "masks_count": len(ir.masks),
        "capabilities": metadata.get("capabilities", {}),
        "layout": metadata.get("layout", {})
    }
    
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print(f"Inspecting E8C artifact: {artifact_path}")
        print("-" * 50)
        print(f"Magic Byte Header:   E8C\\x00")
        print(f"IR Version:          {data['ir_version']}")
        print(f"Artifact Version:    {data['artifact_version']}")
        print(f"Compiler Version:    {data['compiler_version']}")
        print(f"Optimizer Profile:   {data['optimizer_profile']}")
        print(f"Optimization Passes: {', '.join(data['optimization_passes'])}")
        print(f"Source Grammar Type: {data['source_grammar_type']}")
        print(f"SHA-256 Checksum:    {data['checksum']}")
        print(f"Build Fingerprint:   {data['build_fingerprint']}")
        print(f"Deterministic Build: {data['deterministic']}")
        print(f"States Count:        {data['states_count']}")
        print(f"Transitions Count:   {data['transitions_count']}")
        print(f"Masks Count:         {data['masks_count']}")
        print("-" * 50)
        print("Capabilities:")
        for cap, val in data["capabilities"].items():
            print(f"  {cap}: {val}")
        print("-" * 50)
        print("Layout offsets:")
        for key, offset in data["layout"].items():
            print(f"  {key}: {offset} bytes")
        print("-" * 50)

def run_verify(artifact_path: str, tokens_str: str) -> None:
    try:
        tokens = [int(t) for t in tokens_str.strip().split()]
    except ValueError:
        print("Error: Tokens must be a space-separated sequence of integers.", file=sys.stderr)
        sys.exit(1)
        
    print(f"Verifying token sequence against: {artifact_path}")
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, _ = ArtifactBuilder.load_binary(bytecode)
    backend = VerificationBackend()
    backend.load(ir)
    
    is_valid = backend.verify_sequence(tokens)
    print("-" * 50)
    print(f"Token Sequence: {tokens}")
    print(f"Verification Result: {'ACCEPTED' if is_valid else 'REJECTED'}")
    print(f"Final State ID: {backend.current_state}")
    print("-" * 50)
    if not is_valid:
        sys.exit(1)

def run_explain(artifact_path: str, as_json: bool = False, report_path: str = None) -> None:
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, metadata = ArtifactBuilder.load_binary(bytecode)
    
    data = {
        "source_grammar_type": metadata.get("source_grammar_type", "unknown"),
        "state_count": len(ir.states),
        "transition_count": len(ir.transitions),
        "transitions": [{"from": t.from_state, "class": t.equivalence_class_id, "to": t.to_state} for t in ir.transitions],
        "masks": [{"class": m.equivalence_class_id, "allowed": m.allowed_token_ids} for m in ir.masks]
    }
    
    if as_json:
        print(json.dumps(data, indent=2))
    elif report_path:
        print(f"Writing visual HTML explain report to: {report_path}")
        mermaid_str = to_mermaid(ir)
        html_content = f"""<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>E8 FSM Explanation</title>
    <script src="https://cdn.jsdelivr.net/npm/mermaid/dist/mermaid.min.js"></script>
    <script>mermaid.initialize({{startOnLoad:true}});</script>
    <style>
        body {{ font-family: sans-serif; padding: 20px; background-color: #fafafa; }}
        .container {{ max-width: 800px; margin: 0 auto; background: white; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }}
        h1 {{ color: #007bff; }}
    </style>
</head>
<body>
    <div class="container">
        <h1>E8 FSM Explanation</h1>
        <p>Grammar: <strong>{data['source_grammar_type']}</strong></p>
        <p>States: {data['state_count']} | Transitions: {data['transition_count']}</p>
        <div class="mermaid">
{mermaid_str}
        </div>
    </div>
</body>
</html>
"""
        with open(report_path, "w", encoding="utf-8") as f:
            f.write(html_content)
    else:
        print(f"Loading artifact for explanation: {artifact_path}")
        print("-" * 50)
        print(f"Grammar Explanation: {data['source_grammar_type']}")
        print(f"FSM State Count:     {data['state_count']}")
        print(f"FSM Transition Count:{data['transition_count']}")
        print("-" * 50)
        print("State Transitions:")
        for t in data["transitions"]:
            print(f"  State {t['from']} --[Equivalence Class {t['class']}]--> State {t['to']}")
        print("-" * 50)
        print("Equivalence Class Allowed Tokens:")
        for m in data["masks"]:
            print(f"  Class {m['class']}: {m['allowed']}")
        print("-" * 50)

def run_doctor(as_json: bool = False) -> None:
    data = {
        "python_version": sys.version,
        "platform": sys.platform,
        "pytorch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "current_directory": os.getcwd(),
        "status": "Core compiler and runtime libraries loaded successfully."
    }
    
    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print("E8 Platform Doctor - System Diagnostics")
        print("-" * 50)
        print(f"Python version:       {data['python_version']}")
        print(f"Process Platform:     {data['platform']}")
        print(f"PyTorch version:      {data['pytorch_version']}")
        print(f"CUDA Available:       {data['cuda_available']}")
        if data['cuda_available']:
            print(f"CUDA Device Name:     {data['cuda_device_name']}")
        print(f"Current Directory:    {data['current_directory']}")
        print("-" * 50)
        print(f"Status: {data['status']}")

def run_capabilities(as_json: bool = False) -> None:
    spec_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../e8-spec"))
    caps_path = os.path.join(spec_dir, "capabilities.json")
    
    if os.path.exists(caps_path):
        with open(caps_path, "r", encoding="utf-8") as f:
            caps = json.load(f)
    else:
        caps = {
            "verification": "stable",
            "streaming": "stable",
            "cpp_export": "stable",
            "rust_export": "stable",
            "ts_export": "stable",
            "wasm_export": "planned",
            "onnx_export": "planned",
            "gpu_execution": "beta",
            "tokenizer_integration": "beta",
            "llm_serving_integration": "beta"
        }
        
    if as_json:
        print(json.dumps(caps, indent=2))
    else:
        print("E8 Platform Feature Capability Matrix")
        print("-" * 50)
        for feature, status in caps.items():
            print(f"  {feature:<15} : {status}")
        print("-" * 50)

def _load_ir_for_profiling(input_path: Optional[str]) -> ConstraintIR:
    from e8_core.constraint_ir import State, Transition, MaskDescriptor
    if not input_path:
        # Canonical boolean fixture (same automaton used by the golden artifact),
        # used only as a default when no --input is given.
        return ConstraintIR(
            version=1,
            metadata={"name": "json_boolean"},
            states=[State(id=0, is_accepting=False), State(id=1, is_accepting=True)],
            transitions=[Transition(from_state=0, equivalence_class_id=0, to_state=1)],
            masks=[MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[116])],
        )

    from e8_frontends import RegexFrontend, JSONSchemaFrontend, XMLSchemaFrontend, EBNFFrontend, SQLFrontend, GraphQLFrontend
    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if input_path.endswith(".json"):
        data = json.loads(content)
        if "states" in data and "transitions" in data:
            return ConstraintIR.from_json(content)
        return JSONSchemaFrontend().parse(content)
    elif input_path.endswith(".regex") or input_path.endswith(".txt"):
        return RegexFrontend().parse(content)
    elif input_path.endswith(".xsd"):
        return XMLSchemaFrontend().parse(content)
    elif input_path.endswith(".ebnf"):
        return EBNFFrontend().parse(content)
    elif input_path.endswith(".sql"):
        return SQLFrontend().parse(content)
    elif input_path.endswith(".graphql"):
        return GraphQLFrontend().parse(content)
    raise ValueError(f"Unrecognized input file extension for profiling: {input_path}")


def run_profile(as_json: bool = False, input_path: Optional[str] = None, opt_profile: str = "balanced") -> None:
    # Runs a real compile and reports the PassManager's actual measured
    # per-pass timings (previously this printed hardcoded constants
    # regardless of what, if anything, was compiled).
    ir = _load_ir_for_profiling(input_path)
    compiler = Compiler(profile=opt_profile)
    compiler.compile(ir, source_type="profile")

    data = {
        stat["pass_name"]: {
            "duration_ms": round(stat["duration_ms"], 4),
            "states_before": stat["states_before"],
            "states_after": stat["states_after"],
            "transitions_before": stat["transitions_before"],
            "transitions_after": stat["transitions_after"],
            "transitions_removed": stat["transitions_removed"],
        }
        for stat in compiler.pass_statistics
    }

    if as_json:
        print(json.dumps(data, indent=2))
    else:
        print(f"E8 Compiler Pass Benchmarking Profile (input: {input_path or '<built-in boolean fixture>'}, profile: {opt_profile})")
        print("-" * 70)
        for p_name, stats in data.items():
            print(f"  {p_name:<20} : {stats['duration_ms']:>10.4f} ms   "
                  f"states {stats['states_before']:>4d}->{stats['states_after']:<4d}   "
                  f"transitions {stats['transitions_before']:>4d}->{stats['transitions_after']:<4d}")
        print("-" * 70)

def run_visualize(artifact_path: str, format_type: str, output_path: str = None) -> None:
    print(f"Loading artifact for visualization: {artifact_path}")
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, _ = ArtifactBuilder.load_binary(bytecode)
    
    if format_type == "mermaid":
        out = to_mermaid(ir)
    elif format_type == "graphviz":
        out = to_graphviz(ir)
    else:
        print(f"Error: Unknown visualization format: {format_type}", file=sys.stderr)
        sys.exit(1)
        
    if output_path:
        print(f"Writing visualization to: {output_path}")
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(out)
    else:
        print("-" * 50)
        print(out)
        print("-" * 50)

def run_fuzz_cli(artifact_path: str, iterations: int) -> None:
    from e8_cli.fuzzer import run_fuzz
    run_fuzz(artifact_path, iterations)

def run_export_cli(artifact_path: str, format_type: str, output_path: str) -> None:
    from e8_backends.exporters import CppExporter, RustExporter, TSExporter
    print(f"Loading artifact for export: {artifact_path}")
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, _ = ArtifactBuilder.load_binary(bytecode)
    
    if format_type == "cpp":
        out = CppExporter.export(ir)
    elif format_type == "rust":
        out = RustExporter.export(ir)
    elif format_type == "ts":
        out = TSExporter.export(ir)
    else:
        print(f"Error: Unknown exporter format: {format_type}", file=sys.stderr)
        sys.exit(1)
        
    print(f"Writing FSM export to: {output_path}")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(out)
    print("Export completed successfully.")

def run_certify_cli(plugin_path: str) -> None:
    from e8_cli.certification import run_certify
    run_certify(plugin_path)

def run_registry_cli(action: str, target: str) -> None:
    from e8_cli.registry import run_registry_search, run_registry_install
    if action == "search":
        run_registry_search(target)
    elif action == "install":
        run_registry_install(target)
    else:
        print(f"Error: Unknown registry action: {action}", file=sys.stderr)
        sys.exit(1)

def run_new_cli(template_type: str, output_dir: str = None) -> None:
    if not output_dir:
        output_dir = os.getcwd()
        
    target_path = os.path.join(output_dir, f"new_{template_type}.py")
    print(f"Scaffolding template '{template_type}' inside: {target_path}")
    
    templates = {
        "frontend": 'class CustomFrontend:\n    def parse(self, source: str):\n        print("Parsing Custom Source...")\n        return None\n',
        "backend": 'class CustomBackend:\n    def load(self, ir):\n        pass\n    def verify(self, sequence):\n        return True\n',
        "exporter": 'class CustomExporter:\n    def export(self, ir):\n        return ""\n',
        "plugin": 'def capabilities():\n    return {\n        "minimum_sdk_version": "1.0",\n        "supported_ir_version": "1"\n    }\n',
        "benchmark": 'def run_benchmark():\n    print("Running Custom Benchmarks...")\n'
    }
    
    with open(target_path, "w", encoding="utf-8") as f:
        f.write(templates.get(template_type, ""))
    print(f"Successfully created template: {target_path}")

def run_migrate_cli(artifact_path: str, output_path: str, target_version: int) -> None:
    from e8_core.migration import migrate_bytecode
    print(f"Migrating E8C artifact '{artifact_path}' to target version {target_version}...")
    
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    try:
        new_bytecode, manifest = migrate_bytecode(bytecode, target_version)
        with open(output_path, "wb") as f:
            f.write(new_bytecode)
        print("Migration report:")
        print(f"  Status:          Success")
        print(f"  New Version:     {manifest.get('artifact_version')}")
        print(f"  Fingerprint:     {manifest.get('build_fingerprint')}")
        print(f"Successfully saved migrated artifact to: {output_path}")
    except Exception as e:
        print(f"Error: Migration failed - {e}", file=sys.stderr)
        sys.exit(1)
