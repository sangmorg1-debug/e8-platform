"""
Mutation testing for compiled Constraint IR.

An earlier planning document (outside this repo) proposed:

    Mutation Score = Killed Mutants / Total Mutants >= 95%

...as a design goal, with no actual mutation-testing infrastructure anywhere
in the codebase (verified: no framework, no harness, not even a stub).

Scope, stated honestly: this mutates compiled *ConstraintIR* structures
(remove a transition, flip an accept flag, retarget a transition, shrink/grow
a mask) and checks whether a corpus of known accept/reject token sequences --
captured from the automaton before mutation -- still produces the same
verdicts after mutation. A mutant is "killed" if at least one known sequence
flips its accept/reject outcome; it "survives" if none do. This is IR/
behavioral mutation testing, not source-code mutation testing (a tool like
`mutmut` mutating e8_core's Python source and re-running pytest would be a
different, heavier undertaking -- not attempted here).
"""
import copy
import random
from dataclasses import dataclass
from typing import Any, Callable, List, Tuple

from e8_core.constraint_ir import ConstraintIR
from e8_runtime.reference import ReferenceRuntime


@dataclass
class Mutant:
    description: str
    ir: ConstraintIR


def _shortest_path(adj: dict, start: int, targets: set, mask_by_class: dict):
    """BFS shortest path (as a token list) from `start` to any state in
    `targets`. Returns None if unreachable."""
    if start in targets:
        return []
    from collections import deque
    visited = {start}
    queue = deque([(start, [])])
    while queue:
        state, tokens = queue.popleft()
        for t in adj.get(state, []):
            if t.to_state in visited:
                continue
            tok = mask_by_class.get(t.equivalence_class_id)
            if tok is None:
                continue
            new_tokens = tokens + [tok]
            if t.to_state in targets:
                return new_tokens
            visited.add(t.to_state)
            queue.append((t.to_state, new_tokens))
    return None


def _capture_oracle_sequences(ir: ConstraintIR, rng: random.Random) -> List[Tuple[List[int], bool]]:
    """Coverage-guided oracle: for every transition, tries to build one
    accepting walk from state 0 that traverses it (shortest-path to the
    transition, the transition itself, then shortest-path onward to an
    accepting state). This is what makes "remove_transition" mutants
    reliably detectable, unlike a handful of blind random walks which tend
    to miss most transitions on any automaton bigger than a few states.
    Corrupted (single-token-swapped) variants are added for reject coverage.
    """
    adj = {}
    for t in ir.transitions:
        adj.setdefault(t.from_state, []).append(t)
    mask_by_class = {m.equivalence_class_id: m.allowed_token_ids[0] for m in ir.masks if m.allowed_token_ids}
    all_tokens = sorted({tok for m in ir.masks for tok in m.allowed_token_ids})
    accepting = {s.id for s in ir.states if s.is_accepting}

    reference = ReferenceRuntime()
    reference.load(ir)

    sequences: List[Tuple[List[int], bool]] = []
    seen = set()

    # Explicitly cover the empty sequence: this is the only oracle case that
    # exercises state 0's own is_accepting flag when state 0 has no
    # self-loop reachable by a zero-length walk (every transition-coverage
    # walk below necessarily consumes at least one token, so without this,
    # flip_accepting[state=0] mutants would systematically survive).
    empty_key = tuple()
    if empty_key not in seen:
        seen.add(empty_key)
        sequences.append(([], reference.verify_sequence([])))

    for t in ir.transitions:
        prefix = _shortest_path(adj, 0, {t.from_state}, mask_by_class)
        if prefix is None:
            continue
        mid_tok = mask_by_class.get(t.equivalence_class_id)
        if mid_tok is None:
            continue
        suffix = _shortest_path(adj, t.to_state, accepting, mask_by_class)
        if suffix is None:
            continue
        tokens = prefix + [mid_tok] + suffix
        key = tuple(tokens)
        if key in seen:
            continue
        seen.add(key)
        expected = reference.verify_sequence(tokens)
        sequences.append((tokens, expected))

    # Reject-coverage: corrupt a handful of the accepting walks above.
    base_accepts = [seq for seq, ok in sequences if ok and len(seq) > 0]
    for tokens in rng.sample(base_accepts, min(8, len(base_accepts))):
        if len(all_tokens) <= 1:
            break
        corrupted = list(tokens)
        idx = rng.randrange(len(corrupted))
        alt = rng.choice([tok for tok in all_tokens if tok != corrupted[idx]])
        corrupted[idx] = alt
        key = tuple(corrupted)
        if key in seen:
            continue
        seen.add(key)
        sequences.append((corrupted, reference.verify_sequence(corrupted)))

    return sequences


def _generate_mutants(ir: ConstraintIR, rng: random.Random) -> List[Mutant]:
    mutants: List[Mutant] = []

    # 1. Remove each transition, one at a time.
    for i in range(len(ir.transitions)):
        mutant_ir = copy.deepcopy(ir)
        removed = mutant_ir.transitions.pop(i)
        mutants.append(Mutant(f"remove_transition[{removed.from_state}->{removed.to_state} class={removed.equivalence_class_id}]", mutant_ir))

    # 2. Flip each state's is_accepting flag, one at a time.
    for i, s in enumerate(ir.states):
        mutant_ir = copy.deepcopy(ir)
        mutant_ir.states[i].is_accepting = not mutant_ir.states[i].is_accepting
        mutants.append(Mutant(f"flip_accepting[state={s.id}]", mutant_ir))

    # 3. Retarget each transition to a different state (if more than one state exists).
    state_ids = [s.id for s in ir.states]
    if len(state_ids) > 1:
        for i, t in enumerate(ir.transitions):
            alt_targets = [sid for sid in state_ids if sid != t.to_state]
            if not alt_targets:
                continue
            mutant_ir = copy.deepcopy(ir)
            mutant_ir.transitions[i].to_state = rng.choice(alt_targets)
            mutants.append(Mutant(f"retarget_transition[{t.from_state}->{t.to_state} => {mutant_ir.transitions[i].to_state}]", mutant_ir))

    # 4. Shrink each non-empty mask by one token.
    for i, m in enumerate(ir.masks):
        if len(m.allowed_token_ids) > 0:
            mutant_ir = copy.deepcopy(ir)
            removed_tok = mutant_ir.masks[i].allowed_token_ids.pop(0)
            mutants.append(Mutant(f"shrink_mask[class={m.equivalence_class_id} remove_token={removed_tok}]", mutant_ir))

    return mutants


def run_mutation_testing(ir: ConstraintIR, seed: int = 0) -> dict:
    rng = random.Random(seed)
    oracle_sequences = _capture_oracle_sequences(ir, rng)
    mutants = _generate_mutants(ir, rng)

    killed, survived_details = 0, []
    for mutant in mutants:
        try:
            mutant_runtime = ReferenceRuntime()
            mutant_runtime.load(mutant.ir)
            detected = False
            for tokens, expected in oracle_sequences:
                try:
                    actual = mutant_runtime.verify_sequence(tokens)
                except Exception:
                    actual = None  # a crash also counts as detection (behavior changed)
                if actual != expected:
                    detected = True
                    break
        except Exception:
            detected = True  # mutant made the IR itself unloadable -> detected

        if detected:
            killed += 1
        else:
            survived_details.append(mutant.description)

    total = len(mutants)
    score = (killed / total) if total else 1.0
    return {
        "total_mutants": total,
        "killed": killed,
        "survived": total - killed,
        "mutation_score": round(score, 4),
        "oracle_sequence_count": len(oracle_sequences),
        "survived_mutants": survived_details,
    }
