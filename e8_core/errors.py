"""
Typed error hierarchy for the E8 compiler platform.

Earlier planning documents (outside this repo) described a structured
diagnostic model (CompileError / ValidationError / ArtifactError / ...) that
was never actually implemented -- every raise site used bare ValueError or
RuntimeError. This module makes that hierarchy real.

Backward compatibility: every concrete error here multiply-inherits from the
builtin exception type it replaces (ValueError or RuntimeError), so existing
`except ValueError` / `pytest.raises(ValueError, ...)` call sites keep
working unchanged, while new code can catch the more specific E8 types.
"""


class E8Error(Exception):
    """Base class for all typed E8 platform errors."""


class CompileError(E8Error):
    """Raised when compilation (frontend parse -> IR, or the Compiler
    orchestrator itself) fails."""


class FrontendError(CompileError, ValueError):
    """Raised when a frontend (regex, JSON Schema, ...) cannot lower its
    source text into a Constraint IR -- malformed syntax, unsupported
    constructs, etc."""


class ValidationError(CompileError, ValueError):
    """Raised when a Constraint IR fails structural validation
    (IRValidator): missing start state, dangling transitions, unmapped
    equivalence classes, and similar invariant violations."""


class OptimizationError(CompileError):
    """Raised when an optimization pass fails, or when a pass is found to
    violate the language-preservation invariant it is required to uphold."""


class ArtifactError(E8Error, ValueError):
    """Raised for corrupted, truncated, tampered, or version-incompatible
    `.e8c` binary artifacts (bad magic, short header, checksum mismatch,
    unsupported layout version, ...)."""


class BackendError(E8Error, RuntimeError):
    """Raised for execution/runtime backend failures not covered by a
    normal accept/reject outcome (e.g. no IR loaded, ambiguous transition)."""


class VerificationError(BackendError):
    """Raised for verification-backend failures that are not simply
    'sequence rejected' -- e.g. an ambiguous or malformed automaton that
    cannot produce a well-defined accept/reject answer."""
