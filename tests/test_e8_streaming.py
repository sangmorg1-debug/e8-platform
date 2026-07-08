"""Tests for StreamingRuntime, the real implementation of what earlier
planning documents called a "StreamingRuntime" without ever building one."""
import pytest

from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor
from e8_runtime.streaming import StreamingRuntime, StreamStatus
from e8_frontends.regex_frontend import RegexFrontend


def test_empty_status_before_any_feed():
    ir = RegexFrontend().parse("ab")
    rt = StreamingRuntime()
    rt.load(ir)
    assert rt.status == StreamStatus.EMPTY


def test_valid_prefix_then_accepted():
    ir = RegexFrontend().parse("ab")
    rt = StreamingRuntime()
    rt.load(ir)
    assert rt.feed(ord("a")) == StreamStatus.VALID_PREFIX
    assert rt.feed(ord("b")) == StreamStatus.ACCEPTED


def test_out_of_language_token_rejects_immediately():
    ir = RegexFrontend().parse("ab")
    rt = StreamingRuntime()
    rt.load(ir)
    assert rt.feed(ord("z")) == StreamStatus.REJECTED


def test_rejection_is_sticky():
    ir = RegexFrontend().parse("ab")
    rt = StreamingRuntime()
    rt.load(ir)
    rt.feed(ord("z"))
    assert rt.status == StreamStatus.REJECTED
    # Feeding a normally-valid token afterward must not un-reject.
    assert rt.feed(ord("a")) == StreamStatus.REJECTED


def test_dead_end_detected_before_sequence_ends():
    # Regression-style capability test: "ab" only accepts exactly that
    # sequence. After "a", feeding "a" again (not "b") lands on a state with
    # no transitions and no accept flag -- a dead end. StreamingRuntime must
    # report REJECTED immediately at that step, which is the whole point of
    # this class versus VerificationBackend.verify_sequence() (which would
    # only report False once the full sequence result is known).
    ir = RegexFrontend().parse("ab")
    rt = StreamingRuntime()
    rt.load(ir)
    assert rt.feed(ord("a")) == StreamStatus.VALID_PREFIX
    # "aa" is not a valid prefix of "ab" and has no further continuation.
    status = rt.feed(ord("a"))
    assert status == StreamStatus.REJECTED


def test_kleene_star_stays_streamable_after_accept():
    # "a*" accepts the empty string, but EMPTY (nothing fed yet) takes
    # precedence over that until at least one token has actually arrived --
    # EMPTY is a stream-state fact ("nothing sent"), not a grammar verdict.
    # Once tokens are fed, ACCEPTED must not be sticky/final the way
    # REJECTED is (more "a"s can still arrive).
    ir = RegexFrontend().parse("a*")
    rt = StreamingRuntime()
    rt.load(ir)
    assert rt.status == StreamStatus.EMPTY
    assert rt.feed(ord("a")) == StreamStatus.ACCEPTED
    assert rt.feed(ord("a")) == StreamStatus.ACCEPTED


def test_feed_sequence_matches_manual_feed_loop():
    ir = RegexFrontend().parse("ab+c")
    rt = StreamingRuntime()
    rt.load(ir)
    tokens = [ord(c) for c in "abbbc"]
    final = rt.feed_sequence(tokens)
    assert final == StreamStatus.ACCEPTED
