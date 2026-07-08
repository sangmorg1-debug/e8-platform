import argparse
import sys
from e8_cli.commands import run_compile, run_inspect, run_verify, run_explain, run_doctor, run_visualize, run_fuzz_cli, run_export_cli, run_certify_cli, run_registry_cli, run_capabilities, run_profile, run_new_cli, run_migrate_cli

def main() -> None:
    parser = argparse.ArgumentParser(
        description="E8 Platform Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Task Groups:
  Project:      new, init, migrate
  Compilation:  compile, verify, export, dump, visualize
  Diagnostics:  explain, inspect, doctor, stats, profile
  Testing:      benchmark, fuzz, diff, repro
  Environment:  cache, registry, plugins, env, clean
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="E8 command to run")
    
    # Project/Compilation Group
    new_parser = subparsers.add_parser("new", help="Scaffold a new E8 developer template")
    new_parser.add_argument("type", choices=["frontend", "backend", "exporter", "plugin", "benchmark"], help="Template type")
    new_parser.add_argument("--output-dir", help="Output directory path (default: current directory)")

    compile_parser = subparsers.add_parser("compile", help="Compile a ConstraintIR JSON to .e8c binary")
    compile_parser.add_argument("input", help="Path to input ConstraintIR JSON file")
    compile_parser.add_argument("output", help="Path to output .e8c binary file")
    compile_parser.add_argument("--profile", default="balanced", choices=["speed", "balanced", "deterministic"],
                               help="Optimizer profile profile (default: balanced)")
    compile_parser.add_argument("--report", default=None, help="Path to write the HTML optimization report")
    compile_parser.add_argument("--openapi-path", default=None, help="OpenAPI operation path, e.g. /users (required for .openapi input)")
    compile_parser.add_argument("--openapi-method", default="get", help="OpenAPI HTTP method (default: get)")
    compile_parser.add_argument("--openapi-status", default="200", help="OpenAPI response status code (default: 200)")
    compile_parser.add_argument("--openapi-request-body", action="store_true", help="Target the operation's requestBody instead of a response")
    compile_parser.add_argument("--ebnf-start-rule", default=None, help="Start rule name for .ebnf input (default: first rule defined)")
                               
    verify_parser = subparsers.add_parser("verify", help="Verify a token sequence against a compiled .e8c binary")
    verify_parser.add_argument("artifact", help="Path to compiled .e8c file")
    verify_parser.add_argument("tokens", help="Space-separated token sequence (e.g. '116 114 117 101')")
    
    visualize_parser = subparsers.add_parser("visualize", help="Visualize compiled .e8c transitions")
    visualize_parser.add_argument("artifact", help="Path to compiled .e8c file")
    visualize_parser.add_argument("--format", default="mermaid", choices=["mermaid", "graphviz"],
                                 help="Visualization graph format (default: mermaid)")
    visualize_parser.add_argument("--output", default=None, help="Path to write the generated graph file")
    
    # Diagnostics Group
    inspect_parser = subparsers.add_parser("inspect", help="Inspect and display .e8c artifact metadata")
    inspect_parser.add_argument("artifact", help="Path to compiled .e8c file")
    inspect_parser.add_argument("--json", action="store_true", help="Output as JSON")
    
    explain_parser = subparsers.add_parser("explain", help="Display full transition tables and equivalence class mappings")
    explain_parser.add_argument("artifact", help="Path to compiled .e8c file")
    explain_parser.add_argument("--json", action="store_true", help="Output as JSON")
    explain_parser.add_argument("--html", help="Path to write the visual HTML report")
    
    export_parser = subparsers.add_parser("export", help="Export compiled .e8c transitions to target source bindings")
    export_parser.add_argument("artifact", help="Path to compiled .e8c file")
    export_parser.add_argument("output", help="Path to output source file")
    export_parser.add_argument("--format", default="cpp", choices=["cpp", "rust", "ts"],
                               help="Target exporter format (default: cpp)")
                               
    fuzz_parser = subparsers.add_parser("fuzz", help="Fuzz verify transitions on compiled .e8c")
    fuzz_parser.add_argument("artifact", help="Path to compiled .e8c file")
    fuzz_parser.add_argument("--iterations", type=int, default=1000, help="Number of fuzz iterations (default: 1000)")

    fuzz_pipeline_parser = subparsers.add_parser(
        "fuzz-pipeline",
        help="Fuzz the full compiler pipeline (random grammar -> frontend -> optimize -> package -> C ABI -> backends -> export)",
    )
    fuzz_pipeline_parser.add_argument("--iterations", type=int, default=200, help="Number of random patterns to compile (default: 200)")
    fuzz_pipeline_parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility (default: 0)")


    certify_parser = subparsers.add_parser("certify", help="Certify a community plugin conforms to E8 standards")
    certify_parser.add_argument("plugin", help="Path to the plugin source file")
    
    registry_parser = subparsers.add_parser("registry", help="Query and interact with E8 package registries")
    registry_parser.add_argument("action", choices=["search", "install"], help="Registry action")
    registry_parser.add_argument("target", help="Registry search query or install target package name")
    
    doctor_parser = subparsers.add_parser("doctor", help="Run system sanity checks and diagnostics")
    doctor_parser.add_argument("--json", action="store_true", help="Output as JSON")
    
    capabilities_parser = subparsers.add_parser("capabilities", help="Print feature capability matrix")
    capabilities_parser.add_argument("--json", action="store_true", help="Output as JSON")
    
    profile_parser = subparsers.add_parser("profile", help="Profile optimization passes")
    profile_parser.add_argument("input", nargs="?", default=None,
                               help="Path to a .json/.regex/.txt source to profile (default: built-in boolean fixture)")
    profile_parser.add_argument("--profile", dest="opt_profile", default="balanced",
                               choices=["speed", "balanced", "deterministic", "tiny", "memory", "debug", "research"],
                               help="Optimizer profile to compile with (default: balanced)")
    profile_parser.add_argument("--json", action="store_true", help="Output as JSON")
    
    migrate_parser = subparsers.add_parser("migrate", help="Migrate compiled .e8c to new artifact version")
    migrate_parser.add_argument("artifact", help="Path to compiled .e8c file")
    migrate_parser.add_argument("output", help="Path to output migrated file")
    migrate_parser.add_argument("--target-version", type=int, default=2, help="Target schema version (default: 2)")
    
    args = parser.parse_args()
    
    if args.command == "new":
        run_new_cli(args.type, args.output_dir)
    elif args.command == "compile":
        run_compile(args.input, args.output, args.profile, args.report,
                    openapi_path=args.openapi_path, openapi_method=args.openapi_method,
                    openapi_status=args.openapi_status, openapi_request_body=args.openapi_request_body,
                    ebnf_start_rule=args.ebnf_start_rule)
    elif args.command == "inspect":
        run_inspect(args.artifact, args.json)
    elif args.command == "verify":
        run_verify(args.artifact, args.tokens)
    elif args.command == "explain":
        run_explain(args.artifact, args.json, args.html)
    elif args.command == "visualize":
        run_visualize(args.artifact, args.format, args.output)
    elif args.command == "export":
        run_export_cli(args.artifact, args.format, args.output)
    elif args.command == "fuzz":
        run_fuzz_cli(args.artifact, args.iterations)
    elif args.command == "fuzz-pipeline":
        from e8_cli.pipeline_fuzzer import run_pipeline_fuzz_cli
        run_pipeline_fuzz_cli(args.iterations, args.seed)
    elif args.command == "certify":
        run_certify_cli(args.plugin)
    elif args.command == "registry":
        run_registry_cli(args.action, args.target)
    elif args.command == "migrate":
        run_migrate_cli(args.artifact, args.output, args.target_version)
    elif args.command == "doctor":
        run_doctor(args.json)
    elif args.command == "capabilities":
        run_capabilities(args.json)
    elif args.command == "profile":
        run_profile(args.json, args.input, args.opt_profile)
    else:
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()
