"""Verifies the typed error hierarchy (e8_core.errors) is actually wired
into every raise site it claims to cover, and that it stays backward
compatible with the bare ValueError/RuntimeError call sites it replaced.
"""
import pytest
from e8_core.errors import (
    E8Error, CompileError, FrontendError, ValidationError,
    ArtifactError, BackendError,
)
from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_core.pass_manager import IRValidator
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.compiler import Compiler
from e8_frontends.regex_frontend import RegexFrontend
from e8_frontends.json_schema_frontend import JSONSchemaFrontend
from e8_runtime.backend import VerificationBackend, ExecutionBackend


def test_hierarchy_shape():
    assert issubclass(ValidationError, CompileError)
    assert issubclass(FrontendError, CompileError)
    assert issubclass(CompileError, E8Error)
    assert issubclass(ArtifactError, E8Error)
    assert issubclass(BackendError, E8Error)
    # Backward compatibility: these must still be catchable the old way.
    assert issubclass(ValidationError, ValueError)
    assert issubclass(FrontendError, ValueError)
    assert issubclass(ArtifactError, ValueError)
    assert issubclass(BackendError, RuntimeError)


def test_ir_validator_raises_validation_error():
    ir = ConstraintIR(states=[State(id=1, is_accepting=True)], transitions=[], masks=[])
    with pytest.raises(ValidationError):
        IRValidator.validate(ir)
    # and it's still catchable as plain ValueError for old call sites
    with pytest.raises(ValueError):
        IRValidator.validate(ir)


def test_artifact_builder_raises_artifact_error_on_corruption():
    with pytest.raises(ArtifactError):
        ArtifactBuilder.load_binary(b"too short")
    with pytest.raises(ArtifactError):
        ArtifactBuilder.load_binary(b"XXXX" + b"\x00" * 200)


def test_compiler_raises_compile_error_on_unknown_profile():
    with pytest.raises(CompileError):
        Compiler(profile="not-a-real-profile")


def test_regex_frontend_raises_frontend_error():
    with pytest.raises(FrontendError):
        RegexFrontend().parse("(unterminated")


def test_json_schema_frontend_raises_frontend_error():
    with pytest.raises(FrontendError):
        JSONSchemaFrontend().parse('{"type": "array"}')


def test_backends_raise_backend_error_when_unloaded():
    with pytest.raises(BackendError):
        VerificationBackend().verify_token(1)
    with pytest.raises(BackendError):
        ExecutionBackend().get_allowed_mask()
