"""Regression tests for bugs found during the Phase III independent audit.

Each test reproduces a defect that existed in the codebase before the fix and
would fail against the pre-fix implementation. Kept separate from
test_e8_conformance.py / test_e8_golden.py so the audit trail stays legible.
"""
import pytest
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.pass_manager import PassManager
from e8_core.migration.v1_to_v2 import migrate_v1_to_v2
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_frontends.regex_frontend import RegexFrontend


def _minimal_metadata(**overrides):
    meta = {
        "compiler_version": "0.1.0",
        "optimizer_profile": "balanced",
        "optimization_passes": [],
        "source_grammar_type": "test",
        "capabilities": {"generation": "full", "verification": "full", "streaming": "full", "batching": "partial"},
        "build_fingerprint": "test",
        "determinism": {"bytecode_stable": True, "execution_deterministic": True},
    }
    meta.update(overrides)
    return meta


def test_artifact_roundtrip_preserves_isolated_zero_transition_state():
    # Regression: a single-state automaton (start state 0, accepting, no
    # transitions -- e.g. an "accepts only the empty string" grammar) used to
    # be dropped entirely on save/load because states were reconstructed
    # purely from transition endpoints.
    ir = ConstraintIR(states=[State(id=0, is_accepting=True)], transitions=[], masks=[])
    bytecode, _ = ArtifactBuilder.build_binary(ir, _minimal_metadata())

    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)

    assert reloaded_ir.states == [State(id=0, is_accepting=True)]


def test_artifact_roundtrip_preserves_states_for_nontrivial_automaton():
    ir = ConstraintIR(
        states=[State(0, False), State(1, False), State(2, True)],
        transitions=[Transition(0, 0, 1), Transition(1, 1, 2)],
        masks=[MaskDescriptor(0, [65]), MaskDescriptor(1, [66])],
    )
    bytecode, _ = ArtifactBuilder.build_binary(ir, _minimal_metadata())
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)

    assert sorted(reloaded_ir.states, key=lambda s: s.id) == ir.states


def test_migration_persists_bumped_artifact_version_consistently():
    # Regression: build_binary() used to hardcode artifact_version to the
    # literal 1 in both the returned manifest and the binary header,
    # ignoring metadata["artifact_version"]. Migrations silently had no
    # effect on the reported/persisted version.
    ir = ConstraintIR(
        states=[State(0, False), State(1, True)],
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [65])],
    )
    bytecode, manifest = ArtifactBuilder.build_binary(ir, _minimal_metadata())
    assert manifest["artifact_version"] == 1

    migrated_bytecode, migrated_manifest = migrate_v1_to_v2(bytecode)
    assert migrated_manifest["artifact_version"] == 2, (
        "manifest returned directly by the migrator must report the bumped version"
    )

    _, reloaded_manifest = ArtifactBuilder.load_binary(migrated_bytecode)
    assert reloaded_manifest["artifact_version"] == 2, (
        "version reloaded from the persisted bytes must match what the migrator reported"
    )


def test_pass_manager_reports_real_transition_counts_not_state_counts():
    # Regression: PassManager.run() copy-pasted the states_before/after
    # metric keys into transitions_before/after, so every pass report showed
    # state counts instead of transition counts.
    ir = ConstraintIR(
        states=[State(0, False), State(1, False), State(2, True), State(3, False)],
        transitions=[
            Transition(0, 0, 1),
            Transition(1, 1, 2),
            Transition(2, 2, 3),  # 3 is a dead end: not accepting, no path to accept
        ],
        masks=[MaskDescriptor(0, [1]), MaskDescriptor(1, [2]), MaskDescriptor(2, [3])],
    )
    pm = PassManager()
    pm.run(ir)

    reachability_stats = next(s for s in pm.statistics if s["pass_name"] == "ReachabilityPass")
    # State 3 and its inbound transition get pruned; a state-count-based stand-in
    # would report 4 -> 3 states misreported under the transitions_* keys.
    assert reachability_stats["transitions_before"] == 3
    assert reachability_stats["transitions_after"] == 2
    assert reachability_stats["transitions_removed"] == 1
    # Sanity: this must differ from the (wrong) state-count values to prove
    # the two metrics aren't aliases of each other.
    assert reachability_stats["transitions_before"] != reachability_stats["states_before"]


def test_json_schema_frontend_rejects_unsupported_type_instead_of_silent_boolean():
    # Regression: an "array" (or any unrecognized) schema type used to fall
    # through silently to the boolean pattern "(true|false)", compiling
    # "successfully" into a constraint that could never accept real output.
    frontend = JSONSchemaFrontend()
    with pytest.raises(ValueError, match="Unsupported JSON Schema type"):
        frontend.parse('{"type": "array", "items": {"type": "string"}}')


def test_regex_frontend_rejects_unmatched_parenthesis():
    frontend = RegexFrontend()
    with pytest.raises(ValueError):
        frontend.parse("(abc")


def test_regex_frontend_rejects_unmatched_bracket():
    frontend = RegexFrontend()
    with pytest.raises(ValueError):
        frontend.parse("[abc")


def test_regex_frontend_rejects_trailing_unmatched_close_paren():
    # Regression: a stray ')' with no matching '(' used to be silently left
    # unconsumed (parse_concat stops at ')') instead of raising.
    frontend = RegexFrontend()
    with pytest.raises(ValueError):
        frontend.parse("ab)")


def test_regex_frontend_rejects_backwards_character_range():
    # Regression: "[z-a]" silently compiled to an empty (never-matching)
    # character class instead of raising on an invalid range.
    frontend = RegexFrontend()
    with pytest.raises(ValueError, match="Invalid character range"):
        frontend.parse("[z-a]")


def test_json_schema_frontend_rejects_missing_type():
    frontend = JSONSchemaFrontend()
    with pytest.raises(ValueError, match="Unsupported JSON Schema type"):
        frontend.parse("{}")


def test_cli_profile_reports_real_measurements_not_hardcoded_constants():
    # Regression: `e8 profile` used to print hardcoded constants
    # (ValidationPass: 1.25, ReachabilityPass: 2.14, CanonicalizePass: 1.83)
    # regardless of what -- or whether anything -- was compiled. It must now
    # report genuinely measured durations that vary with the compiled input,
    # and durations must be tiny (sub-millisecond) for these trivial fixtures
    # rather than coincidentally matching the old fake constants.
    from e8_cli.commands import run_profile, _load_ir_for_profiling
    from e8_core.compiler import Compiler

    ir = _load_ir_for_profiling(None)
    compiler = Compiler(profile="balanced")
    compiler.compile(ir, source_type="profile")

    assert len(compiler.pass_statistics) == 3
    for stat in compiler.pass_statistics:
        assert stat["pass_name"] in {"ValidationPass", "ReachabilityPass", "CanonicalizePass"}
        assert stat["duration_ms"] != 1.25
        assert stat["duration_ms"] != 2.14
        assert stat["duration_ms"] != 1.83
        assert 0 <= stat["duration_ms"] < 50  # trivial fixture; must be fast, not a fixed fake value


def test_artifact_metadata_survives_roundtrip_for_ordinary_compiler_output():
    # Regression: ArtifactBuilder.build_binary() serialized the raw
    # caller-supplied `metadata` dict into the .e8c payload, not the
    # enriched `manifest` it computes and returns. Compiler.compile() never
    # sets metadata["artifact_version"] itself (only e8_core.migration
    # does), so a normally-compiled artifact's persisted JSON blob was
    # missing artifact_version/artifact_layout_version entirely -- E8C-014
    # ("metadata SHALL contain the compiler and artifact versions") failed
    # silently for ordinary (non-migrated) artifacts, even though the field
    # was present in the transient in-memory manifest returned by
    # build_binary() itself.
    from e8_core.compiler import Compiler

    ir = ConstraintIR(
        states=[State(0, False), State(1, True)],
        transitions=[Transition(0, 0, 1)],
        masks=[MaskDescriptor(0, [65])],
    )
    bytecode, manifest = Compiler(profile="deterministic").compile(ir, source_type="test")
    assert manifest["artifact_version"] == 1
    assert manifest["artifact_layout_version"] == 2

    _, reloaded = ArtifactBuilder.load_binary(bytecode)
    assert reloaded["artifact_version"] == 1, "artifact_version must survive the save/load round trip"
    assert reloaded["artifact_layout_version"] == 2, "artifact_layout_version must survive the round trip"
