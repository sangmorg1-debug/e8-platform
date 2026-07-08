import os

def create_doc(dir_name, title, content):
    path = f"docs/{dir_name}/README.md"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"# E8 {title} Documentation\n\n{content}\n")
    print(f"Created: {path}")

def main():
    create_doc("architecture", "Architecture Overview", "This section documents the global E8 architecture, separating compilation, runtime execution, and edge targets.")
    create_doc("compiler", "Compiler", "Detailed architecture details of the E8 frontend parser, PassManager, and bytecode optimization pipelines.")
    create_doc("runtime", "Runtime", "Details on stateless runtime execution, allowed token masks queries, and Hugging Face logit processors.")
    create_doc("plugins", "Plugins", "Guidelines for community authors to build and certify custom plugins using `e8 certify` diagnostics.")
    create_doc("backends", "Backends", "Reference specifications for target output backends including C++, Rust, and WebAssembly (WASM).")
    create_doc("passes", "Passes", "Documentation for compiler passes: ValidationPass, ReachabilityPass, CanonicalizePass.")
    create_doc("ir", "Constraint IR", "Specifications of E8 Constraint IR representation graphs, schemas, and state invariants.")
    create_doc("benchmarks", "Benchmarks", "Information on performance targets, Golden Artifact regression tests, and versioned corpora.")

if __name__ == "__main__":
    main()
