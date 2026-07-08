"""
EBNF frontend: a real grammar compiler, not a regex-composition wrapper.

Unlike JSONSchemaFrontend/XMLSchemaFrontend/OpenAPIFrontend (which all
synthesize a regex string and hand it to RegexFrontend), this frontend
parses actual EBNF syntax into an AST, resolves non-terminal references by
inline expansion, and builds an NFA directly using RegexFrontend's own
Thompson-construction primitives (NFA.from_literal/concatenate/alternate/
kleene_star/from_epsilon) -- then reuses RegexFrontend.nfa_to_ir() for the
subset-construction (NFA -> DFA -> ConstraintIR) step, so that logic isn't
duplicated a third time.

Grammar (of the EBNF subset this frontend accepts):

    grammar := { rule } ;
    rule    := identifier "=" expr ";" ;
    expr    := term { "|" term } ;              (alternation)
    term    := factor { "," factor } ;           (concatenation)
    factor  := string | identifier
             | "(" expr ")"                      (grouping)
             | "[" expr "]"                      (optional)
             | "{" expr "}" ;                    (zero-or-more)

Example:

    digit  = "0" | "1" | "2" | "3" | "4" | "5" | "6" | "7" | "8" | "9" ;
    sign   = "+" | "-" ;
    number = [ sign ], digit, { digit } ;

Known scope limits:
    - Non-terminal references must be non-recursive (no rule may reference
      itself, directly or transitively) -- this compiler only builds finite
      automata, so unbounded recursion (e.g. a balanced-parentheses grammar)
      cannot be represented and is rejected with a clear error rather than
      silently truncated or hanging.
    - No repetition counts/ranges (only "zero or more" via `{ }` and
      "zero or one" via `[ ]`; no `{2,4}`-style bounds).
    - Terminals are literal strings only -- no built-in character classes
      (unlike RegexFrontend's `[a-z]`); compose them from explicit
      alternation of single-character literals if needed.
"""
from typing import Dict, List, Optional, Tuple
from e8_core.constraint_ir import ConstraintIR
from e8_core.errors import FrontendError
from e8_frontends.regex_frontend import NFA, RegexFrontend


# --- AST node types (plain tuples for simplicity: (kind, payload)) ---------
# ("literal", str)          a quoted terminal string
# ("ref", str)              reference to another rule by name
# ("concat", [node, ...])   sequence
# ("alt", [node, ...])      alternation
# ("opt", node)             optional (zero or one)
# ("rep", node)             zero or more


class _Lexer:
    SYMBOLS = set("=;,|()[]{}")

    def __init__(self, source: str):
        self.source = source
        self.index = 0
        self.length = len(source)

    def _skip_ws(self):
        while self.index < self.length and self.source[self.index].isspace():
            self.index += 1

    def tokens(self) -> List[Tuple[str, str]]:
        toks = []
        while True:
            self._skip_ws()
            if self.index >= self.length:
                toks.append(("EOF", ""))
                break
            c = self.source[self.index]
            if c in ('"', "'"):
                quote = c
                start = self.index
                self.index += 1
                buf = []
                while self.index < self.length and self.source[self.index] != quote:
                    buf.append(self.source[self.index])
                    self.index += 1
                if self.index >= self.length:
                    raise FrontendError(f"Unterminated string literal starting at position {start} in EBNF source.")
                self.index += 1  # consume closing quote
                toks.append(("STRING", "".join(buf)))
            elif c in self.SYMBOLS:
                toks.append((c, c))
                self.index += 1
            elif c.isalpha() or c == "_":
                start = self.index
                while self.index < self.length and (self.source[self.index].isalnum() or self.source[self.index] == "_"):
                    self.index += 1
                toks.append(("IDENT", self.source[start:self.index]))
            else:
                raise FrontendError(f"Unexpected character {c!r} at position {self.index} in EBNF source.")
        return toks


class _Parser:
    def __init__(self, tokens: List[Tuple[str, str]]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Tuple[str, str]:
        return self.tokens[self.pos]

    def _advance(self) -> Tuple[str, str]:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def _expect(self, kind: str) -> Tuple[str, str]:
        tok = self._peek()
        if tok[0] != kind:
            raise FrontendError(f"Expected {kind!r} but found {tok[0]!r} ({tok[1]!r}) in EBNF source.")
        return self._advance()

    def parse_grammar(self) -> Dict[str, tuple]:
        rules: Dict[str, tuple] = {}
        order: List[str] = []
        while self._peek()[0] != "EOF":
            name_tok = self._expect("IDENT")
            name = name_tok[1]
            if name in rules:
                raise FrontendError(f"Duplicate rule definition: {name!r}.")
            self._expect("=")
            expr = self._parse_expr()
            self._expect(";")
            rules[name] = expr
            order.append(name)
        if not rules:
            raise FrontendError("EBNF source contains no rule definitions.")
        return rules, order

    def _parse_expr(self) -> tuple:
        terms = [self._parse_term()]
        while self._peek()[0] == "|":
            self._advance()
            terms.append(self._parse_term())
        return terms[0] if len(terms) == 1 else ("alt", terms)

    def _parse_term(self) -> tuple:
        factors = [self._parse_factor()]
        while self._peek()[0] == ",":
            self._advance()
            factors.append(self._parse_factor())
        return factors[0] if len(factors) == 1 else ("concat", factors)

    def _parse_factor(self) -> tuple:
        kind, value = self._peek()
        if kind == "STRING":
            self._advance()
            return ("literal", value)
        elif kind == "IDENT":
            self._advance()
            return ("ref", value)
        elif kind == "(":
            self._advance()
            expr = self._parse_expr()
            self._expect(")")
            return expr
        elif kind == "[":
            self._advance()
            expr = self._parse_expr()
            self._expect("]")
            return ("opt", expr)
        elif kind == "{":
            self._advance()
            expr = self._parse_expr()
            self._expect("}")
            return ("rep", expr)
        raise FrontendError(f"Unexpected token {kind!r} ({value!r}) while parsing an EBNF factor.")


def _literal_nfa(text: str) -> NFA:
    if text == "":
        return NFA.from_epsilon()
    nfa = NFA.from_literal(ord(text[0]))
    for ch in text[1:]:
        nfa = NFA.concatenate(nfa, NFA.from_literal(ord(ch)))
    return nfa


class EBNFFrontend:
    def __init__(self):
        self.regex_compiler = RegexFrontend()

    def _build_nfa(self, node: tuple, rules: Dict[str, tuple], visiting: set) -> NFA:
        kind = node[0]
        if kind == "literal":
            return _literal_nfa(node[1])
        elif kind == "ref":
            name = node[1]
            if name not in rules:
                raise FrontendError(f"EBNF grammar references undefined rule: {name!r}.")
            if name in visiting:
                chain = " -> ".join(list(visiting) + [name])
                raise FrontendError(
                    f"EBNF grammar contains a recursive rule reference ({chain}). "
                    f"Only non-recursive (finite) grammars are supported -- this compiler builds finite automata."
                )
            return self._build_nfa(rules[name], rules, visiting | {name})
        elif kind == "concat":
            parts = [self._build_nfa(child, rules, visiting) for child in node[1]]
            result = parts[0]
            for part in parts[1:]:
                result = NFA.concatenate(result, part)
            return result
        elif kind == "alt":
            parts = [self._build_nfa(child, rules, visiting) for child in node[1]]
            result = parts[0]
            for part in parts[1:]:
                result = NFA.alternate(result, part)
            return result
        elif kind == "opt":
            inner = self._build_nfa(node[1], rules, visiting)
            return NFA.alternate(inner, NFA.from_epsilon())
        elif kind == "rep":
            inner = self._build_nfa(node[1], rules, visiting)
            return NFA.kleene_star(inner)
        raise FrontendError(f"Unknown EBNF AST node kind: {kind!r}.")

    def parse(self, source: str, start_rule: Optional[str] = None) -> ConstraintIR:
        tokens = _Lexer(source).tokens()
        rules, order = _Parser(tokens).parse_grammar()

        if start_rule is None:
            start_rule = order[0]
        elif start_rule not in rules:
            raise FrontendError(f"Start rule {start_rule!r} not found in grammar. Known rules: {sorted(rules.keys())}.")

        nfa = self._build_nfa(("ref", start_rule), rules, visiting=set())
        ir = self.regex_compiler.nfa_to_ir(nfa, annotations={"source_rule": f"ebnf: {start_rule}"})
        return ir
