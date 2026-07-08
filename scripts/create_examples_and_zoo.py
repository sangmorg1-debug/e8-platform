import os

def create_file(path, content):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"Created: {path}")

def main():
    # 1. Examples
    example_dirs = ["ebnf", "protobuf", "graphql", "sql", "agent_verification", "streaming", "vllm", "transformers", "llama_cpp"]
    for d in example_dirs:
        create_file(
            f"examples/{d}/README.md",
            f"# E8 {d.capitalize()} Example\nReference implementations for E8 {d} constraints.\n"
        )
        
    # 2. Versioned Corpora
    create_file(
        "e8-bench/corpus_2026.1/README.md",
        "# E8 Versioned Benchmark Corpus 2026.1\nStable baseline testing corpus for 2026 H1 releases.\n"
    )
    create_file(
        "e8-bench/corpus_2026.2/README.md",
        "# E8 Versioned Benchmark Corpus 2026.2\nStable baseline testing corpus for 2026 H2 releases.\n"
    )
    
    # 3. Schema Zoo
    zoo_files = ["invoice", "calendar", "address", "email", "github", "openapi"]
    for z in zoo_files:
        create_file(
            f"registry/json/{z}.json",
            f"{{\n  \"$schema\": \"http://json-schema.org/draft-07/schema#\",\n  \"title\": \"{z.capitalize()}Schema\",\n  \"type\": \"object\"\n}}\n"
        )

if __name__ == "__main__":
    main()
