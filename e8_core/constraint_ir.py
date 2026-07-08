import json
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

@dataclass
class State:
    id: int
    is_accepting: bool

@dataclass
class Transition:
    from_state: int
    equivalence_class_id: int
    to_state: int

@dataclass
class MaskDescriptor:
    equivalence_class_id: int
    allowed_token_ids: List[int]

@dataclass
class ConstraintIR:
    version: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)
    states: List[State] = field(default_factory=list)
    transitions: List[Transition] = field(default_factory=list)
    masks: List[MaskDescriptor] = field(default_factory=list)
    annotations: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "version": self.version,
            "metadata": self.metadata,
            "states": [{"id": s.id, "is_accepting": s.is_accepting} for s in self.states],
            "transitions": [
                {
                    "from_state": t.from_state,
                    "equivalence_class_id": t.equivalence_class_id,
                    "to_state": t.to_state
                } for t in self.transitions
            ],
            "masks": [
                {
                    "equivalence_class_id": m.equivalence_class_id,
                    "allowed_token_ids": m.allowed_token_ids
                } for m in self.masks
            ],
            "annotations": self.annotations
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ConstraintIR":
        states = [State(id=s["id"], is_accepting=s["is_accepting"]) for s in data.get("states", [])]
        transitions = [
            Transition(
                from_state=t["from_state"],
                equivalence_class_id=t["equivalence_class_id"],
                to_state=t["to_state"]
            ) for t in data.get("transitions", [])
        ]
        masks = [
            MaskDescriptor(
                equivalence_class_id=m["equivalence_class_id"],
                allowed_token_ids=m["allowed_token_ids"]
            ) for m in data.get("masks", [])
        ]
        return cls(
            version=data.get("version", 1),
            metadata=data.get("metadata", {}),
            states=states,
            transitions=transitions,
            masks=masks,
            annotations=data.get("annotations", {})
        )

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    @classmethod
    def from_json(cls, json_str: str) -> "ConstraintIR":
        return cls.from_dict(json.loads(json_str))
