import time
from typing import List, Dict, Any, Tuple
from e8_core.constraint_ir import ConstraintIR, State, Transition
from e8_core.errors import ValidationError

# Binary layout bounds (see e8_core/artifact_builder.py): state IDs and
# to/from_state fields are packed as unsigned 32-bit (`<I`), equivalence
# class IDs as unsigned 16-bit (`<H`). An IR that violates these silently
# crashed ArtifactBuilder.build_binary() with a raw, uncaught
# `struct.error: argument out of range` -- not even a plain ValueError,
# let alone a typed E8 error. Caught here instead, at IR-validation time,
# with a clean ValidationError naming the offending field.
_UINT32_MAX = 2**32 - 1
_UINT16_MAX = 2**16 - 1


class IRValidator:
    @staticmethod
    def validate(ir: ConstraintIR) -> None:
        state_id_list = [s.id for s in ir.states]
        state_ids = set(state_id_list)
        if len(state_id_list) != len(state_ids):
            seen = set()
            dupes = sorted({sid for sid in state_id_list if sid in seen or seen.add(sid)})
            raise ValidationError(f"Constraint IR contains duplicate state IDs: {dupes} (IR-001).")
        if 0 not in state_ids:
            raise ValidationError("Constraint IR must contain exactly one start state with ID 0 (IR-001).")

        for s in ir.states:
            if not (0 <= s.id <= _UINT32_MAX):
                raise ValidationError(
                    f"State ID {s.id} is out of range for the binary artifact format "
                    f"(must fit in an unsigned 32-bit integer: 0..{_UINT32_MAX})."
                )

        for t in ir.transitions:
            if t.from_state not in state_ids:
                raise ValidationError(f"Transition references non-existent state ID: {t.from_state}")
            if t.to_state not in state_ids:
                raise ValidationError(f"Transition references non-existent state ID: {t.to_state}")
            if not (0 <= t.equivalence_class_id <= _UINT16_MAX):
                raise ValidationError(
                    f"Transition equivalence_class_id {t.equivalence_class_id} is out of range "
                    f"for the binary artifact format (must fit in an unsigned 16-bit integer: 0..{_UINT16_MAX})."
                )

        mask_classes = {m.equivalence_class_id for m in ir.masks}
        for t in ir.transitions:
            if t.equivalence_class_id not in mask_classes:
                raise ValidationError(f"Transition references unmapped equivalence class: {t.equivalence_class_id}")

        for m in ir.masks:
            if not (0 <= m.equivalence_class_id <= _UINT16_MAX):
                raise ValidationError(
                    f"Mask equivalence_class_id {m.equivalence_class_id} is out of range "
                    f"for the binary artifact format (must fit in an unsigned 16-bit integer: 0..{_UINT16_MAX})."
                )
            for tok in m.allowed_token_ids:
                if not (0 <= tok <= _UINT32_MAX):
                    raise ValidationError(
                        f"Mask token ID {tok} (equivalence_class_id={m.equivalence_class_id}) is out of range "
                        f"for the binary artifact format (must fit in an unsigned 32-bit integer: 0..{_UINT32_MAX})."
                    )

class PassMetadata:
    def __init__(self, name: str, version: str, category: str, required: bool):
        self.name = name
        self.version = version
        self.category = category
        self.required = required

class BasePass:
    metadata: PassMetadata

    def name(self) -> str:
        return self.metadata.name if hasattr(self, "metadata") else self.__class__.__name__

    def version(self) -> str:
        return self.metadata.version if hasattr(self, "metadata") else "1.0.0"

    def requires(self) -> List[str]:
        return []

    def invalidates(self) -> List[str]:
        return []

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        raise NotImplementedError()

    def metrics(self) -> Dict[str, Any]:
        return getattr(self, "_metrics", {})

class ValidationPass(BasePass):
    metadata = PassMetadata("ValidationPass", "1.0", "Validation", True)

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        IRValidator.validate(ir)
        self._metrics = {
            "states_before": len(ir.states),
            "states_after": len(ir.states),
            "transitions_removed": 0,
            "memory_saved": 0
        }
        return ir

class CanonicalizePass(BasePass):
    metadata = PassMetadata("CanonicalizePass", "1.0", "Semantic", True)

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        states_before = len(ir.states)
        transitions_before = len(ir.transitions)
        
        old_to_new = {0: 0}
        next_new_id = 1
        
        visited = {0}
        queue = [0]
        adj = {}
        for t in ir.transitions:
            adj.setdefault(t.from_state, []).append(t.to_state)
            
        while queue:
            curr = queue.pop(0)
            for neighbor in sorted(adj.get(curr, [])):
                if neighbor not in visited:
                    visited.add(neighbor)
                    old_to_new[neighbor] = next_new_id
                    next_new_id += 1
                    queue.append(neighbor)
                    
        for s in ir.states:
            if s.id not in old_to_new:
                old_to_new[s.id] = next_new_id
                next_new_id += 1
                
        new_states = [State(id=old_to_new[s.id], is_accepting=s.is_accepting) for s in ir.states]
        new_states.sort(key=lambda s: s.id)
        
        new_transitions = []
        for t in ir.transitions:
            new_transitions.append(Transition(
                from_state=old_to_new[t.from_state],
                equivalence_class_id=t.equivalence_class_id,
                to_state=old_to_new[t.to_state]
            ))
        new_transitions.sort(key=lambda t: (t.from_state, t.equivalence_class_id, t.to_state))
        
        ir.states = new_states
        ir.transitions = new_transitions
        
        self._metrics = {
            "states_before": states_before,
            "states_after": len(ir.states),
            "transitions_removed": transitions_before - len(ir.transitions),
            "memory_saved": max(0, (states_before - len(ir.states)) * 256)
        }
        return ir

class ReachabilityPass(BasePass):
    metadata = PassMetadata("ReachabilityPass", "1.0", "Semantic", True)

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        states_before = len(ir.states)
        transitions_before = len(ir.transitions)
        
        reachable_from_start = {0}
        queue = [0]
        adj = {}
        for t in ir.transitions:
            adj.setdefault(t.from_state, []).append(t.to_state)
            
        while queue:
            curr = queue.pop(0)
            for neighbor in adj.get(curr, []):
                if neighbor not in reachable_from_start:
                    reachable_from_start.add(neighbor)
                    queue.append(neighbor)
                    
        can_reach_accept = set()
        reverse_adj = {}
        for t in ir.transitions:
            reverse_adj.setdefault(t.to_state, []).append(t.from_state)
            
        accept_states = [s.id for s in ir.states if s.is_accepting]
        queue = list(accept_states)
        for s in accept_states:
            can_reach_accept.add(s)
            
        while queue:
            curr = queue.pop(0)
            for neighbor in reverse_adj.get(curr, []):
                if neighbor not in can_reach_accept:
                    can_reach_accept.add(neighbor)
                    queue.append(neighbor)
                    
        valid_states = reachable_from_start.intersection(can_reach_accept)
        valid_states.add(0)
        
        new_states = [s for s in ir.states if s.id in valid_states]
        new_transitions = [t for t in ir.transitions if t.from_state in valid_states and t.to_state in valid_states]
        
        ir.states = new_states
        ir.transitions = new_transitions
        
        self._metrics = {
            "states_before": states_before,
            "states_after": len(ir.states),
            "transitions_removed": transitions_before - len(ir.transitions),
            "memory_saved": max(0, (states_before - len(ir.states)) * 256)
        }
        return ir

class MinimizationPass(BasePass):
    """
    DFA state minimization via Moore's partition-refinement algorithm:
    merges states that are language-equivalent (identical acceptance, and
    for every input symbol transition to states that are themselves
    equivalent) into one state, producing a smaller but language-identical
    automaton. Runs after ReachabilityPass (only live states are worth
    minimizing) and before CanonicalizePass (renumbers the result).

    This closes a real, previously-documented gap: `speed`/`balanced`/
    `deterministic`/`tiny`/`memory` compiler profiles used to run the exact
    same three passes with no DFA/Hopcroft minimization anywhere, despite
    such a pass appearing in earlier planning documents and despite
    `tiny`/`memory`/`speed` explicitly implying state-count reduction.
    `tests/test_e8_determinism.py::test_semantic_determinism_across_profiles`
    was written in anticipation of exactly this change (its own docstring:
    "exists as a regression guard for any future profile-specific
    optimization that changes behavior") and is the primary correctness
    check that minimization doesn't alter accept/reject behavior.

    Undefined (state, symbol) transitions are treated as an implicit shared
    "dead" state (never accepting) rather than left unhandled -- the
    standard way to make a partial DFA total before minimizing, so states
    that both lack a transition on the same symbol are correctly treated as
    equivalent on that symbol instead of vacuously distinguished.
    """
    metadata = PassMetadata("MinimizationPass", "1.0", "Optimization", False)

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        states_before = len(ir.states)
        transitions_before = len(ir.transitions)

        state_ids = sorted(s.id for s in ir.states)
        accepting = {s.id for s in ir.states if s.is_accepting}
        alphabet = sorted({t.equivalence_class_id for t in ir.transitions})

        delta: Dict[Tuple[int, int], int] = {}
        for t in ir.transitions:
            delta[(t.from_state, t.equivalence_class_id)] = t.to_state

        DEAD = -1

        def target(state: int, symbol: int) -> int:
            return delta.get((state, symbol), DEAD)

        # Initial partition: accepting (1) vs non-accepting (0). Iterating
        # `state_ids` (sorted, so the start state 0 -- guaranteed to exist
        # and be the minimum ID by IRValidator -- is always processed
        # first) means the start state's class is always assigned id 0,
        # satisfying downstream invariants without extra remapping.
        partition: Dict[int, int] = {sid: (1 if sid in accepting else 0) for sid in state_ids}

        def partition_of(s: int) -> int:
            return -1 if s == DEAD else partition[s]

        while True:
            signature = {
                sid: (partition[sid],) + tuple(partition_of(target(sid, sym)) for sym in alphabet)
                for sid in state_ids
            }
            sig_to_class: Dict[tuple, int] = {}
            new_partition: Dict[int, int] = {}
            for sid in state_ids:
                sig = signature[sid]
                if sig not in sig_to_class:
                    sig_to_class[sig] = len(sig_to_class)
                new_partition[sid] = sig_to_class[sig]
            if new_partition == partition:
                break
            partition = new_partition

        old_to_new = partition

        new_states_by_class: Dict[int, State] = {}
        for sid in state_ids:
            cls = old_to_new[sid]
            if cls not in new_states_by_class:
                new_states_by_class[cls] = State(id=cls, is_accepting=(sid in accepting))
        new_states = sorted(new_states_by_class.values(), key=lambda s: s.id)

        new_transitions_set = set()
        for sid in state_ids:
            for sym in alphabet:
                to = target(sid, sym)
                if to == DEAD:
                    continue
                new_transitions_set.add((old_to_new[sid], sym, old_to_new[to]))
        new_transitions = [
            Transition(from_state=f, equivalence_class_id=c, to_state=t)
            for (f, c, t) in sorted(new_transitions_set)
        ]

        ir.states = new_states
        ir.transitions = new_transitions

        self._metrics = {
            "states_before": states_before,
            "states_after": len(ir.states),
            "transitions_removed": transitions_before - len(ir.transitions),
            "memory_saved": max(0, (states_before - len(ir.states)) * 256),
        }
        return ir


class PassManager:
    def __init__(self, passes: List[BasePass] = None):
        self.passes = passes if passes is not None else [
            ValidationPass(),
            ReachabilityPass(),
            CanonicalizePass()
        ]
        self.statistics: List[Dict[str, Any]] = []

    def run(self, ir: ConstraintIR) -> ConstraintIR:
        self.statistics.clear()
        current_ir = ir
        
        for p in self.passes:
            start_time = time.perf_counter()
            
            current_ir = p.run(current_ir)
            
            IRValidator.validate(current_ir)
            
            end_time = time.perf_counter()
            duration_ms = (end_time - start_time) * 1000.0
            
            metrics = p.metrics()
            transitions_removed = metrics.get("transitions_removed", 0)
            transitions_after = len(current_ir.transitions)
            transitions_before = transitions_after + transitions_removed
            self.statistics.append({
                "pass_name": p.name(),
                "category": getattr(p.metadata, "category", "Optimization"),
                "duration_ms": duration_ms,
                "states_before": metrics.get("states_before", len(current_ir.states)),
                "states_after": metrics.get("states_after", len(current_ir.states)),
                "transitions_before": transitions_before,
                "transitions_after": transitions_after,
                "transitions_removed": transitions_removed,
                "memory_saved": metrics.get("memory_saved", 0)
            })
            
        return current_ir
