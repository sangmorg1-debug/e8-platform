"""Compiles a fixed corpus under profile=deterministic and prints SHA-256
hashes as a JSON array. Meant to be run as a subprocess under different
PYTHONHASHSEED values to check for hash-randomization-induced
nondeterminism -- see tests/test_e8_determinism.py and
docs/compatibility.md ("Verified Status Log") for what this does and does
not prove.
"""
import hashlib
import json

from e8_core.compiler import Compiler
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend

PATTERNS = ["abc", "a|b|c", "ab+", "[a-c]*", "(ab|cd)+", "a?b*c+"]
SCHEMAS = [
    {"type": "object", "properties": {"a": {"type": "boolean"}, "b": {"type": "integer"}, "c": {"type": "string"}}},
    {"type": "object", "properties": {f"f{i}": {"type": "string"} for i in range(6)}},
]


def compile_corpus_hashes():
    hashes = []
    for p in PATTERNS:
        ir = RegexFrontend().parse(p)
        bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="regex")
        hashes.append(hashlib.sha256(bytecode).hexdigest())
    for s in SCHEMAS:
        ir = JSONSchemaFrontend().parse(json.dumps(s))
        bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="json_schema")
        hashes.append(hashlib.sha256(bytecode).hexdigest())
    return hashes


if __name__ == "__main__":
    print(json.dumps(compile_corpus_hashes()))
