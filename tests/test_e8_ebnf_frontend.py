import pytest

from e8_core.compiler import Compiler
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import FrontendError
from e8_frontends.ebnf_frontend import EBNFFrontend
from e8_runtime.reference import ReferenceRuntime


def _compile_and_load(grammar: str, start_rule=None):
    ir = EBNFFrontend().parse(grammar, start_rule=start_rule)
    bytecode, _ = Compiler(profile="deterministic").compile(ir, source_type="ebnf")
    reloaded_ir, _ = ArtifactBuilder.load_binary(bytecode)
    rt = ReferenceRuntime()
    rt.load(reloaded_ir)
    return rt


def test_single_literal_rule():
    rt = _compile_and_load('greeting = "hi" ;')
    assert rt.verify_sequence([ord(c) for c in "hi"]) is True
    assert rt.verify_sequence([ord(c) for c in "bye"]) is False


def test_alternation():
    rt = _compile_and_load('bit = "0" | "1" ;')
    assert rt.verify_sequence([ord("0")]) is True
    assert rt.verify_sequence([ord("1")]) is True
    assert rt.verify_sequence([ord("2")]) is False


def test_concatenation():
    rt = _compile_and_load('word = "a", "b", "c" ;')
    assert rt.verify_sequence([ord(c) for c in "abc"]) is True
    assert rt.verify_sequence([ord(c) for c in "ab"]) is False


def test_optional():
    rt = _compile_and_load('maybe_x = [ "x" ], "y" ;')
    assert rt.verify_sequence([ord(c) for c in "y"]) is True
    assert rt.verify_sequence([ord(c) for c in "xy"]) is True
    assert rt.verify_sequence([ord(c) for c in "xxy"]) is False


def test_repetition_zero_or_more():
    rt = _compile_and_load('as = { "a" } ;')
    assert rt.verify_sequence([]) is True
    assert rt.verify_sequence([ord("a")]) is True
    assert rt.verify_sequence([ord("a"), ord("a"), ord("a")]) is True
    assert rt.verify_sequence([ord("b")]) is False


def test_grouping():
    rt = _compile_and_load('pair = ("a", "b") | ("c", "d") ;')
    assert rt.verify_sequence([ord(c) for c in "ab"]) is True
    assert rt.verify_sequence([ord(c) for c in "cd"]) is True
    assert rt.verify_sequence([ord(c) for c in "ad"]) is False


def test_non_terminal_reference_and_reuse():
    grammar = """
    digit = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;
    number = digit, { digit } ;
    """
    rt = _compile_and_load(grammar, start_rule="number")
    assert rt.verify_sequence([ord(c) for c in "42"]) is True
    assert rt.verify_sequence([ord(c) for c in "9"]) is True
    assert rt.verify_sequence([ord(c) for c in "4a"]) is False


def test_default_start_rule_is_first_defined():
    grammar = 'a = "x" ; b = "y" ;'
    rt = _compile_and_load(grammar)  # no start_rule given -> defaults to "a"
    assert rt.verify_sequence([ord("x")]) is True
    assert rt.verify_sequence([ord("y")]) is False


def test_explicit_start_rule_selects_correctly():
    grammar = 'a = "x" ; b = "y" ;'
    rt = _compile_and_load(grammar, start_rule="b")
    assert rt.verify_sequence([ord("y")]) is True
    assert rt.verify_sequence([ord("x")]) is False


def test_direct_self_recursion_rejected():
    with pytest.raises(FrontendError, match="recursive rule reference"):
        EBNFFrontend().parse('a = "x", a ;')


def test_indirect_recursion_rejected():
    with pytest.raises(FrontendError, match="recursive rule reference"):
        EBNFFrontend().parse('a = b ; b = a ;')


def test_undefined_rule_reference_rejected():
    with pytest.raises(FrontendError, match="undefined rule"):
        EBNFFrontend().parse('a = b ;')


def test_unknown_start_rule_rejected():
    with pytest.raises(FrontendError, match="Start rule"):
        EBNFFrontend().parse('a = "x" ;', start_rule="nope")


def test_duplicate_rule_definition_rejected():
    with pytest.raises(FrontendError, match="Duplicate rule"):
        EBNFFrontend().parse('a = "x" ; a = "y" ;')


def test_unterminated_string_rejected():
    with pytest.raises(FrontendError, match="Unterminated string"):
        EBNFFrontend().parse('a = "x ;')


def test_syntax_error_rejected():
    with pytest.raises(FrontendError, match="Expected"):
        EBNFFrontend().parse('a = "x" "y" ;')  # missing comma/pipe between factors


def test_empty_grammar_rejected():
    with pytest.raises(FrontendError, match="no rule definitions"):
        EBNFFrontend().parse("")


def test_unexpected_character_rejected():
    with pytest.raises(FrontendError, match="Unexpected character"):
        EBNFFrontend().parse('a = "x" @ ;')
