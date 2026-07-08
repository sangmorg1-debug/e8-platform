import json
from typing import List, Dict, Set, Tuple, Optional
from e8_core.errors import FrontendError

def merge_nfa(dest: "NFA", src: "NFA") -> Tuple[int, int]:
    id_map = {}
    for s_id in src.states.keys():
        new_s = dest.new_state()
        id_map[s_id] = new_s.id
        
    for s_id, s in src.states.items():
        new_s = dest.states[id_map[s_id]]
        for char_ord, targets in s.transitions.items():
            for t in targets:
                new_s.add_transition(char_ord, id_map[t])
                
    return id_map[src.start_id], id_map[src.accept_id]

class NState:
    def __init__(self, id: int):
        self.id = id
        self.transitions: Dict[Optional[int], Set[int]] = {}

    def add_transition(self, char_ord: Optional[int], target_id: int):
        self.transitions.setdefault(char_ord, set()).add(target_id)

class NFA:
    def __init__(self):
        self.states: Dict[int, NState] = {}
        self.start_id: int = 0
        self.accept_id: int = 0
        self.next_state_id: int = 0

    def new_state(self) -> NState:
        s = NState(self.next_state_id)
        self.states[self.next_state_id] = s
        self.next_state_id += 1
        return s

    @classmethod
    def from_literal(cls, char_ord: int) -> "NFA":
        nfa = cls()
        s0 = nfa.new_state()
        s1 = nfa.new_state()
        nfa.start_id = s0.id
        nfa.accept_id = s1.id
        s0.add_transition(char_ord, s1.id)
        return nfa

    @classmethod
    def from_epsilon(cls) -> "NFA":
        nfa = cls()
        s0 = nfa.new_state()
        s1 = nfa.new_state()
        nfa.start_id = s0.id
        nfa.accept_id = s1.id
        s0.add_transition(None, s1.id)
        return nfa

    @classmethod
    def from_class(cls, char_ords: List[int]) -> "NFA":
        nfa = cls()
        s0 = nfa.new_state()
        s1 = nfa.new_state()
        nfa.start_id = s0.id
        nfa.accept_id = s1.id
        for c in char_ords:
            s0.add_transition(c, s1.id)
        return nfa

    @classmethod
    def concatenate(cls, first: "NFA", second: "NFA") -> "NFA":
        start_2, accept_2 = merge_nfa(first, second)
        first.states[first.accept_id].add_transition(None, start_2)
        first.accept_id = accept_2
        return first

    @classmethod
    def alternate(cls, left: "NFA", right: "NFA") -> "NFA":
        nfa = cls()
        s_start = nfa.new_state()
        s_accept = nfa.new_state()
        nfa.start_id = s_start.id
        nfa.accept_id = s_accept.id

        start_l, accept_l = merge_nfa(nfa, left)
        start_r, accept_r = merge_nfa(nfa, right)

        s_start.add_transition(None, start_l)
        s_start.add_transition(None, start_r)
        nfa.states[accept_l].add_transition(None, s_accept.id)
        nfa.states[accept_r].add_transition(None, s_accept.id)
        return nfa

    @classmethod
    def kleene_star(cls, inner: "NFA") -> "NFA":
        nfa = cls()
        s_start = nfa.new_state()
        s_accept = nfa.new_state()
        nfa.start_id = s_start.id
        nfa.accept_id = s_accept.id

        start_i, accept_i = merge_nfa(nfa, inner)

        s_start.add_transition(None, start_i)
        s_start.add_transition(None, s_accept.id)
        nfa.states[accept_i].add_transition(None, start_i)
        nfa.states[accept_i].add_transition(None, s_accept.id)
        return nfa

class RegexParser:
    def __init__(self, pattern: str):
        self.pattern = pattern
        self.index = 0

    def peek(self) -> Optional[str]:
        if self.index < len(self.pattern):
            return self.pattern[self.index]
        return None

    def consume(self) -> str:
        if self.index >= len(self.pattern):
            raise FrontendError(
                f"Unexpected end of regex pattern {self.pattern!r} while expecting another character "
                f"(likely an unmatched '(' or '[')."
            )
        char = self.pattern[self.index]
        self.index += 1
        return char

    def parse(self) -> NFA:
        nfa = self.parse_alternate()
        if self.index != len(self.pattern):
            raise FrontendError(
                f"Unexpected character {self.pattern[self.index]!r} at position {self.index} "
                f"in regex pattern {self.pattern!r} (likely an unmatched ')')."
            )
        return nfa

    def parse_alternate(self) -> NFA:
        left = self.parse_concat()
        while self.peek() == '|':
            self.consume()
            right = self.parse_concat()
            left = NFA.alternate(left, right)
        return left

    def parse_concat(self) -> NFA:
        left = NFA.from_epsilon()
        first = True
        
        while self.peek() not in [None, ')', '|']:
            right = self.parse_factor()
            if first:
                left = right
                first = False
            else:
                left = NFA.concatenate(left, right)
        return left

    def parse_factor(self) -> NFA:
        base = self.parse_base()
        while self.peek() in ['*', '+', '?']:
            op = self.consume()
            if op == '*':
                base = NFA.kleene_star(base)
            elif op == '+':
                nfa = NFA()
                s_start = nfa.new_state()
                s_accept = nfa.new_state()
                nfa.start_id = s_start.id
                nfa.accept_id = s_accept.id
                
                start_i, accept_i = merge_nfa(nfa, base)
                s_start.add_transition(None, start_i)
                nfa.states[accept_i].add_transition(None, start_i)
                nfa.states[accept_i].add_transition(None, s_accept.id)
                base = nfa
            elif op == '?':
                base = NFA.alternate(base, NFA.from_epsilon())
        return base

    def parse_base(self) -> NFA:
        char = self.peek()
        if char == '(':
            self.consume()
            nfa = self.parse_alternate()
            if self.consume() != ')':
                raise FrontendError("Unmatched parenthesis in regex pattern.")
            return nfa
        elif char == '[':
            self.consume()
            char_ords = []
            negated = False
            if self.peek() == '^':
                self.consume()
                negated = True
            
            while self.peek() not in [None, ']']:
                c = self.consume()
                if self.peek() == '-' and self.index + 1 < len(self.pattern) and self.pattern[self.index + 1] != ']':
                    self.consume()
                    end_c = self.consume()
                    if ord(end_c) < ord(c):
                        raise FrontendError(
                            f"Invalid character range '{c}-{end_c}' in regex pattern {self.pattern!r}: "
                            f"start of range must not be greater than end of range."
                        )
                    for x in range(ord(c), ord(end_c) + 1):
                        char_ords.append(x)
                else:
                    char_ords.append(ord(c))
            
            if self.consume() != ']':
                raise FrontendError("Unmatched bracket in regex pattern.")
                
            if negated:
                all_ords = set(range(32, 127))
                negated_ords = sorted(list(all_ords.difference(set(char_ords))))
                return NFA.from_class(negated_ords)
            return NFA.from_class(char_ords)
        elif char == '.':
            self.consume()
            return NFA.from_class(list(range(32, 127)))
        elif char == '\\':
            self.consume()
            escaped = self.consume()
            if escaped == 'd':
                return NFA.from_class(list(range(ord('0'), ord('9') + 1)))
            elif escaped == 'w':
                ords = list(range(ord('a'), ord('z') + 1)) + list(range(ord('A'), ord('Z') + 1)) + list(range(ord('0'), ord('9') + 1)) + [ord('_')]
                return NFA.from_class(ords)
            elif escaped == 's':
                return NFA.from_class([ord(' '), ord('\t'), ord('\n'), ord('\r')])
            return NFA.from_literal(ord(escaped))
        else:
            c = self.consume()
            return NFA.from_literal(ord(c))

from e8_core.constraint_ir import ConstraintIR, State, Transition, MaskDescriptor

class RegexFrontend:
    def parse(self, pattern: str) -> ConstraintIR:
        parser = RegexParser(pattern)
        nfa = parser.parse()
        return self.nfa_to_ir(nfa, annotations={"source_rule": f"regex: {pattern}"})

    def nfa_to_ir(self, nfa: "NFA", annotations: dict = None) -> ConstraintIR:
        """Subset-construction (NFA -> DFA -> ConstraintIR), factored out of
        parse() so other frontends (see e8_frontends/ebnf_frontend.py) can
        build an NFA directly with the same Thompson-construction primitives
        (NFA.from_literal/concatenate/alternate/kleene_star/from_epsilon)
        and reuse this exact subset-construction logic, rather than
        round-tripping through a synthesized regex string."""

        def epsilon_closure(state_ids: Set[int]) -> Set[int]:
            closure = set(state_ids)
            stack = list(state_ids)
            while stack:
                curr = stack.pop()
                s = nfa.states[curr]
                if None in s.transitions:
                    for target in s.transitions[None]:
                        if target not in closure:
                            closure.add(target)
                            stack.append(target)
            return closure

        def get_transitions(state_ids: Set[int], char_ord: int) -> Set[int]:
            targets = set()
            for s_id in state_ids:
                s = nfa.states[s_id]
                if char_ord in s.transitions:
                    targets.update(s.transitions[char_ord])
            return targets

        alphabet = set()
        for s in nfa.states.values():
            for c in s.transitions.keys():
                if c is not None:
                    alphabet.add(c)

        start_closure = epsilon_closure({nfa.start_id})
        dfa_states: List[Set[int]] = [start_closure]
        dfa_transitions: List[Tuple[int, int, int]] = []
        
        queue = [0]
        while queue:
            curr_dfa_id = queue.pop(0)
            curr_nfa_set = dfa_states[curr_dfa_id]
            
            for char_ord in sorted(alphabet):
                targets = get_transitions(curr_nfa_set, char_ord)
                if not targets:
                    continue
                closure = epsilon_closure(targets)
                
                if closure not in dfa_states:
                    dfa_states.append(closure)
                    new_dfa_id = len(dfa_states) - 1
                    queue.append(new_dfa_id)
                else:
                    new_dfa_id = dfa_states.index(closure)
                
                dfa_transitions.append((curr_dfa_id, char_ord, new_dfa_id))

        states = []
        for i, closure in enumerate(dfa_states):
            is_accept = nfa.accept_id in closure
            states.append(State(id=i, is_accepting=is_accept))

        transitions = []
        masks = []
        char_to_class = {}
        
        # Build one disjoint equivalence class per character to support global token resolution
        for eq_id, char_ord in enumerate(sorted(alphabet)):
            char_to_class[char_ord] = eq_id
            masks.append(MaskDescriptor(
                equivalence_class_id=eq_id,
                allowed_token_ids=[char_ord]
            ))
            
        for from_id, char_ord, to_id in dfa_transitions:
            transitions.append(Transition(
                from_state=from_id,
                equivalence_class_id=char_to_class[char_ord],
                to_state=to_id
            ))

        return ConstraintIR(
            version=1,
            states=states,
            transitions=transitions,
            masks=masks,
            annotations=annotations or {}
        )
