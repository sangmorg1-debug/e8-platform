"""
Corpus conformance checking against the immutable corpus IDs declared in
RELEASE.md ("Stable Test Corpus Identifiers"). Those IDs existed only as
prose before this script and the `e8-bench/corpus/Corpus-000N/` directories
it reads -- there was no actual corpus data, manifest, or golden-hash
enforcement anywhere in the repo.

Policy: once a corpus ID's manifest.json is committed with `"frozen": true`
and golden hashes populated, those hashes never change. A behavior change
that would alter a frozen corpus's compiled output requires a NEW corpus ID,
not an edit to an existing one -- enforced by `check_corpus()` failing loudly
on any mismatch rather than silently accepting the new hash.

Usage:
    python scripts/corpus_conformance.py Corpus-0001
    python scripts/corpus_conformance.py --all
    python scripts/corpus_conformance.py --regenerate Corpus-0002   # only when *adding* a new, not-yet-frozen corpus
"""
import argparse
import hashlib
import json
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from e8_core.compiler import Compiler
from e8_core.constraint_ir import ConstraintIR
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_frontends.xml_schema_frontend import XMLSchemaFrontend
from e8_frontends.openapi_frontend import OpenAPIFrontend
from e8_frontends.ebnf_frontend import EBNFFrontend
from e8_frontends.sql_frontend import SQLFrontend
from e8_frontends.graphql_frontend import GraphQLFrontend

CORPUS_ROOT = os.path.join(REPO_ROOT, "e8-bench", "corpus")


def compile_entry(corpus_dir: str, entry: dict) -> bytes:
    path = os.path.join(corpus_dir, entry["file"])
    with open(path, "r", encoding="utf-8") as f:
        content = f.read().strip()

    if entry["type"] == "regex":
        ir = RegexFrontend().parse(content)
        source_type = "regex"
    elif entry["type"] == "json_schema":
        ir = JSONSchemaFrontend().parse(content)
        source_type = "json_schema"
    elif entry["type"] == "xml_schema":
        ir = XMLSchemaFrontend().parse(content)
        source_type = "xml_schema"
    elif entry["type"] == "openapi":
        ir = OpenAPIFrontend().parse(
            content,
            path=entry["openapi_path"],
            method=entry.get("openapi_method", "get"),
            status=entry.get("openapi_status", "200"),
            request_body=entry.get("openapi_request_body", False),
        )
        source_type = "openapi"
    elif entry["type"] == "ebnf":
        ir = EBNFFrontend().parse(content, start_rule=entry.get("ebnf_start_rule"))
        source_type = "ebnf"
    elif entry["type"] == "sql":
        ir = SQLFrontend().parse(content)
        source_type = "sql"
    elif entry["type"] == "graphql":
        ir = GraphQLFrontend().parse(content)
        source_type = "graphql"
    else:
        raise ValueError(f"Unknown corpus entry type: {entry['type']}")

    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type=source_type)
    return bytecode


def load_manifest(corpus_id: str) -> dict:
    manifest_path = os.path.join(CORPUS_ROOT, corpus_id, "manifest.json")
    with open(manifest_path, "r", encoding="utf-8") as f:
        return json.load(f)


def check_corpus(corpus_id: str) -> list:
    """Returns a list of (entry_name, ok, detail) tuples."""
    manifest = load_manifest(corpus_id)
    corpus_dir = os.path.join(CORPUS_ROOT, corpus_id)
    results = []
    for entry in manifest["entries"]:
        bytecode = compile_entry(corpus_dir, entry)
        actual_hash = hashlib.sha256(bytecode).hexdigest()
        expected_hash = entry.get("golden_sha256")
        if expected_hash is None:
            results.append((entry["name"], False, "no golden_sha256 recorded -- run --regenerate first"))
        elif actual_hash != expected_hash:
            results.append((entry["name"], False, f"hash mismatch: expected {expected_hash}, got {actual_hash}"))
        else:
            results.append((entry["name"], True, actual_hash))
    return results


def regenerate_corpus(corpus_id: str) -> None:
    manifest_path = os.path.join(CORPUS_ROOT, corpus_id, "manifest.json")
    manifest = load_manifest(corpus_id)
    if manifest.get("frozen"):
        raise RuntimeError(
            f"{corpus_id} is frozen (\"frozen\": true in manifest.json). "
            f"Frozen corpus hashes must never be regenerated -- create a new corpus ID instead."
        )
    corpus_dir = os.path.join(CORPUS_ROOT, corpus_id)
    for entry in manifest["entries"]:
        bytecode = compile_entry(corpus_dir, entry)
        entry["golden_sha256"] = hashlib.sha256(bytecode).hexdigest()
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"Regenerated golden hashes for {corpus_id} (not frozen).")


def all_corpus_ids() -> list:
    return sorted(
        name for name in os.listdir(CORPUS_ROOT)
        if os.path.isdir(os.path.join(CORPUS_ROOT, name)) and name.startswith("Corpus-")
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("corpus_id", nargs="?", help="e.g. Corpus-0001")
    parser.add_argument("--all", action="store_true", help="Check every corpus")
    parser.add_argument("--regenerate", metavar="CORPUS_ID", help="Regenerate golden hashes for a non-frozen corpus")
    args = parser.parse_args()

    if args.regenerate:
        regenerate_corpus(args.regenerate)
        sys.exit(0)

    ids = all_corpus_ids() if args.all else ([args.corpus_id] if args.corpus_id else [])
    if not ids:
        parser.print_help()
        sys.exit(1)

    overall_ok = True
    for cid in ids:
        print(f"=== {cid} ===")
        for name, ok, detail in check_corpus(cid):
            status = "PASS" if ok else "FAIL"
            print(f"  [{status}] {name}: {detail}")
            overall_ok = overall_ok and ok

    sys.exit(0 if overall_ok else 1)
