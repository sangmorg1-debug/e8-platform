"""Real mutation testing harness (see e8_cli/mutation_tester.py for the
honest scope note: this mutates compiled ConstraintIR structures and checks
detection via a coverage-guided oracle corpus, not source-code mutation)."""
import json

from e8_cli.mutation_tester import run_mutation_testing
from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend


def _compiled(ir):
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="test")
    optimized_ir, _ = ArtifactBuilder.load_binary(bytecode)
    return optimized_ir


def test_mutation_score_is_genuine_and_nontrivial():
    ir = _compiled(RegexFrontend().parse("ab+"))
    result = run_mutation_testing(ir, seed=7)

    assert result["total_mutants"] > 0
    assert 0.0 <= result["mutation_score"] <= 1.0
    # Not a hardcoded/fake constant: the score must reflect actual detection
    # counts (killed + survived == total).
    assert result["killed"] + result["survived"] == result["total_mutants"]
    # A harness that detects nothing at all would be useless; a reasonable
    # automaton with real oracle coverage should detect a solid majority of
    # structural mutations (empirically ~65-95% across the corpus this was
    # tuned against -- see e8-bench/results/mutation_testing.json).
    assert result["mutation_score"] > 0.5


def test_removing_a_load_bearing_transition_is_always_detected():
    # A transition on the unique shortest accepting path must be caught by
    # construction (the coverage-guided oracle always includes a walk
    # through every transition that lies on some path to an accept state).
    ir = _compiled(RegexFrontend().parse("abc"))
    result = run_mutation_testing(ir, seed=3)
    removal_survivors = [d for d in result["survived_mutants"] if d.startswith("remove_transition")]
    assert removal_survivors == [], f"remove_transition mutants should always be caught, but survived: {removal_survivors}"


def test_mutation_testing_runs_on_json_schema_corpus_without_crashing():
    schema = {"type": "object", "properties": {"a": {"type": "boolean"}}}
    ir = _compiled(JSONSchemaFrontend().parse(json.dumps(schema)))
    result = run_mutation_testing(ir, seed=11)
    assert result["total_mutants"] > 0
    assert result["killed"] + result["survived"] == result["total_mutants"]
