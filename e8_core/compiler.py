from typing import List, Dict, Any, Optional, Tuple
from e8_core.constraint_ir import ConstraintIR
from e8_core.pass_manager import PassManager, BasePass, ValidationPass, ReachabilityPass, CanonicalizePass, MinimizationPass
from e8_core.artifact_builder import ArtifactBuilder
from e8_core.errors import CompileError

class CompilerProfile:
    def __init__(self, name: str, passes: List[BasePass], deterministic: bool = False):
        self.name = name
        self.passes = passes
        self.deterministic = deterministic

class SpeedProfile(CompilerProfile):
    def __init__(self):
        # Fewer states -> fewer transitions ExecutionBackend/VerificationBackend
        # have to linearly scan per step, which is what "speed" actually means
        # for this platform's pure-Python runtime backends (see
        # e8-bench/results/platform_benchmark.json).
        super().__init__(
            "speed",
            [ValidationPass(), ReachabilityPass(), MinimizationPass(), CanonicalizePass()],
            deterministic=False
        )

class BalancedProfile(CompilerProfile):
    def __init__(self):
        # Deliberately NOT minimized: this is the default profile, and
        # e8-bench's frozen corpora / golden artifacts are compiled and
        # hash-checked under profile="deterministic", not "balanced" --
        # but keeping "balanced" conservative (unchanged from its prior
        # behavior) avoids any risk of surprising a caller who compiled
        # against this profile's specific output shape before minimization
        # existed.
        super().__init__(
            "balanced",
            [ValidationPass(), ReachabilityPass(), CanonicalizePass()],
            deterministic=False
        )

class DeterministicProfile(CompilerProfile):
    def __init__(self):
        # Deliberately NOT minimized: e8-bench's frozen corpora
        # (scripts/corpus_conformance.py) and the golden artifact
        # (tests/test_e8_golden.py) are both compiled under this exact
        # profile and hash-checked byte-for-byte. Adding a new pass here
        # would change those bytes and trip the frozen-corpus regeneration
        # guard -- which is working as designed (a real behavior change
        # should get a new corpus ID, not a silent hash update), but that's
        # a deliberate, separate decision, not a side effect of an unrelated
        # optimization pass. "Deterministic" is about byte-for-byte
        # reproducibility across runs, not minimal size -- MinimizationPass
        # itself is deterministic (stable sort orders throughout) and would
        # be safe to add here later under a new corpus generation if wanted.
        super().__init__(
            "deterministic",
            [ValidationPass(), ReachabilityPass(), CanonicalizePass()],
            deterministic=True
        )

class TinyProfile(CompilerProfile):
    def __init__(self):
        super().__init__(
            "tiny",
            [ValidationPass(), ReachabilityPass(), MinimizationPass(), CanonicalizePass()],
            deterministic=True
        )

class MemoryProfile(CompilerProfile):
    def __init__(self):
        super().__init__(
            "memory",
            [ValidationPass(), ReachabilityPass(), MinimizationPass(), CanonicalizePass()],
            deterministic=False
        )

class DebugProfile(CompilerProfile):
    def __init__(self):
        super().__init__(
            "debug",
            [ValidationPass()],
            deterministic=False
        )

class ResearchProfile(CompilerProfile):
    def __init__(self):
        super().__init__(
            "research",
            [],
            deterministic=False
        )

class Compiler:
    def __init__(self, profile: str = "balanced"):
        self.frontends: Dict[str, Any] = {}
        self.backends: Dict[str, Any] = {}
        self.custom_passes: List[BasePass] = []
        self.pass_statistics: List[Dict[str, Any]] = []
        
        self.profiles: Dict[str, CompilerProfile] = {
            "tiny": TinyProfile(),
            "speed": SpeedProfile(),
            "memory": MemoryProfile(),
            "balanced": BalancedProfile(),
            "deterministic": DeterministicProfile(),
            "debug": DebugProfile(),
            "research": ResearchProfile()
        }
        
        # Map optimization levels
        self.opt_levels = {
            "-O0": "debug",
            "-O1": "balanced",
            "-O2": "speed",
            "-O3": "speed",
            "-Os": "memory",
            "-Od": "deterministic",
        }
        
        if profile in self.opt_levels:
            profile = self.opt_levels[profile]
            
        if profile not in self.profiles:
            raise CompileError(f"Unknown compiler profile/level: {profile}")
        self.active_profile = self.profiles[profile]

    def register_frontend(self, name: str, frontend: Any) -> None:
        self.frontends[name] = frontend

    def register_backend(self, name: str, backend: Any) -> None:
        self.backends[name] = backend

    def register_pass(self, opt_pass: BasePass) -> None:
        self.custom_passes.append(opt_pass)

    def capabilities(self) -> Dict[str, Any]:
        return {
            "deterministic": True,
            "incremental": False,
            "parallel": False,
            "signed_artifacts": True,
            "wasm_export": False,
            "profiles": list(self.profiles.keys()),
            "frontends": list(self.frontends.keys()),
            "backends": list(self.backends.keys())
        }

    def compile(self, ir: ConstraintIR, source_type: str = "json") -> Tuple[bytes, Dict[str, Any]]:
        # Run pass manager
        passes = list(self.active_profile.passes) + self.custom_passes
        pm = PassManager(passes)
        optimized_ir = pm.run(ir)
        self.pass_statistics = pm.statistics
        
        # Prepare metadata payload for binary artifact conforming to specs
        accepting_states = [s.id for s in optimized_ir.states if s.is_accepting]
        
        metadata = {
            "compiler_version": "0.1.0",
            "optimizer_profile": self.active_profile.name,
            "optimization_passes": [p.metadata.name for p in passes],
            "source_grammar_type": source_type,
            "accepting_states": accepting_states,
            "capabilities": {
                "generation": "full",
                "verification": "full",
                "streaming": "full",
                "batching": "partial"
            },
            "build_fingerprint": f"fingerprint_{self.active_profile.name}_{source_type}",
            "determinism": {
                "bytecode_stable": self.active_profile.deterministic,
                "execution_deterministic": True
            },
            "annotations": optimized_ir.annotations
        }
        
        # Build binary package
        bytecode, manifest = ArtifactBuilder.build_binary(optimized_ir, metadata)
        return bytecode, manifest
