# E8 SDK Developer Reference

The **E8 SDK** provides programmatic API interfaces to compile and run constraint state machines.

## Compiler API Example
```python
from e8_core import Compiler, ConstraintIR, State, Transition, MaskDescriptor

# 1. Define FSM IR
ir = ConstraintIR(
    version=1,
    states=[
        State(id=0, is_accepting=False),
        State(id=1, is_accepting=True),
    ],
    transitions=[
        Transition(from_state=0, equivalence_class_id=0, to_state=1)
    ],
    masks=[
        MaskDescriptor(equivalence_class_id=0, allowed_token_ids=[100, 200])
    ]
)

# 2. Compile to .e8c binary payload
compiler = Compiler(profile="deterministic")
bytecode, manifest = compiler.compile(ir, source_type="custom")

with open("my_constraint.e8c", "wb") as f:
    f.write(bytecode)
```

## Execution Runtime Example
```python
from e8_runtime import ExecutionBackend, VerificationBackend
from e8_core import ArtifactBuilder

# 1. Load compiled bytes
ir, metadata = ArtifactBuilder.load_binary(bytecode)

# 2. Run verification backend
verifier = VerificationBackend()
verifier.load(ir)

is_valid = verifier.verify_sequence([100]) # Returns True
```
