import sys
import random
from typing import List
from e8_core.artifact_builder import ArtifactBuilder
from e8_runtime.backend import VerificationBackend

def run_fuzz(artifact_path: str, iterations: int = 1000) -> None:
    print(f"Fuzzing artifact: {artifact_path} ({iterations} iterations)")
    with open(artifact_path, "rb") as f:
        bytecode = f.read()
        
    ir, _ = ArtifactBuilder.load_binary(bytecode)
    backend = VerificationBackend()
    backend.load(ir)
    
    # Collect all token IDs allowed across all masks
    known_tokens = []
    for m in ir.masks:
        known_tokens.extend(m.allowed_token_ids)
    known_tokens = list(set(known_tokens))
    
    if not known_tokens:
        known_tokens = [0] # fallback
        
    passed = 0
    failed_crashes = 0
    
    for i in range(iterations):
        # Generate random length (1 to 20) token list
        length = random.randint(1, 20)
        test_tokens = []
        for _ in range(length):
            # Mix of known tokens, random chars, and negative/out-of-bounds tokens
            rand_type = random.random()
            if rand_type < 0.7:
                test_tokens.append(random.choice(known_tokens))
            elif rand_type < 0.9:
                test_tokens.append(random.randint(0, 200000)) # large token space
            else:
                test_tokens.append(random.randint(-1000, -1)) # negative/invalid
                
        try:
            backend.reset()
            # Verify and check it returns a boolean cleanly
            res = backend.verify_sequence(test_tokens)
            assert isinstance(res, bool)
            passed += 1
        except Exception as e:
            print(f"Crash detected on iteration {i} with sequence: {test_tokens}", file=sys.stderr)
            print(f"Exception: {e}", file=sys.stderr)
            failed_crashes += 1
            
    print("-" * 50)
    print(f"Fuzzing completed.")
    print(f"Passed iterations: {passed}")
    print(f"Crashes detected:  {failed_crashes}")
    print("-" * 50)
    
    if failed_crashes > 0:
        sys.exit(1)
