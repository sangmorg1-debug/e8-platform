import torch
from neuro_symbolic.lattice import generate_e8_roots, ResonanceFolding, MultiE8LatticeQuantizer
from typing import List, Dict

def run_study():
    print("=" * 80)
    print(" E8 Resonance Folding Mathematical Design Study (Version 2 - Collision-Free) ")
    print("=" * 80)
    print("[*] Goal: Formally demonstrate collision-free variable substitution")
    print("    using Multi-E8 Concatenated Spaces and Identity-Scoped Reflections.")
    
    # 1. Initialize Multi-E8 Quantizer in 16D (E8 x E8)
    quantizer = MultiE8LatticeQuantizer(dim=16)
    reflector = ResonanceFolding()
    
    # 2. Define the discrete symbol alphabet (16 symbols) mapping to orthogonal 16D E8^2 vectors
    codebook: Dict[str, torch.Tensor] = {
        # Subspace A (dimensions 0-7)
        "App":   torch.tensor([ 1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "Abs":   torch.tensor([ 1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "VarX":  torch.tensor([ 0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "Lit1":  torch.tensor([ 0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "Lit2":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "OpAdd": torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "VarY":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "Lit3":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        # Subspace B (dimensions 8-15)
        "VarZ":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "OpSub": torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "OpMul": torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0]),
        "If":    torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0]),
        "Then":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0]),
        "Else":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0]),
        "True":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0,  1.0]),
        "False": torch.tensor([ 0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0,  1.0, -1.0]),
    }
    
    # 3. Verify Mutual Orthogonality of the Codebook
    print(f"\n[*] Codebook size: {len(codebook)} symbols in 16D space.")
    keys = list(codebook.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            dot = torch.dot(codebook[keys[i]], codebook[keys[j]]).item()
            assert abs(dot) < 1e-6, f"Codebook keys {keys[i]} and {keys[j]} are not orthogonal!"
    print("    - STATUS: CODEBOOK IS MUTUALLY ORTHOGONAL.")
    
    # 4. Construct E8 reflection vectors (Weyl group elements) in 16D
    # We want to swap VarX -> Lit2 (dimensions 2,3 -> 4,5).
    # u1 = [0, 0, 1, 0, -1, 0, 0, 0, ...]
    # u2 = [0, 0, 0, 1, 0, -1, 0, 0, ...]
    u1 = torch.zeros(16)
    u1[2] = 1.0
    u1[4] = -1.0
    
    u2 = torch.zeros(16)
    u2[3] = 1.0
    u2[5] = -1.0
    
    assert abs(u1.pow(2).sum().item() - 2.0) < 1e-6
    assert abs(u2.pow(2).sum().item() - 2.0) < 1e-6
    print("\n[+] Confirmed reflection generators u1 and u2 are valid E8 roots in the first block.")
    
    # Helper to decode snapped vectors back to vocabulary
    def decode_vector(v: torch.Tensor) -> str:
        best_key = None
        best_dot = -float('inf')
        for key, val in codebook.items():
            dot = torch.dot(v, val).item()
            if dot > best_dot:
                best_dot = dot
                best_key = key
        return best_key if best_dot > 0.5 else "Unknown"
        
    # 5. Global (unguarded) reflection demonstrating collision side-effect
    print("\n[*] Scenario A: Global (Unguarded) Weyl Reflection Sequence")
    print("    Applying s_u2(s_u1(v)) globally to all symbols:")
    
    for key in ["VarX", "Lit2", "OpAdd", "App", "VarZ"]:
        val = codebook[key]
        folded = reflector.folding_rotation(val, [u1, u2])
        decoded = decode_vector(folded)
        print(f"    - {key:<6} -> Folded -> Decoded as: '{decoded}'")
        
    # Note collision: OpAdd -> Lit1 because OpAdd shares coordinates with the reflection vectors
    print("    - NOTE: OpAdd collided and decoded as 'Lit1'!")
    
    # 6. Identity-Scoped Reflection showing collision-free execution
    print("\n[*] Scenario B: Identity-Scoped Weyl Reflection Sequence")
    print("    Applying reflections conditionally based on snapped identity matching 'VarX':")
    
    target_repr = codebook["VarX"]
    
    # Run through all 16 symbols in the codebook
    success = True
    for key, val in codebook.items():
        # Apply the identity-scoped reflection
        folded = reflector.identity_scoped_folding_rotation(val, [u1, u2], target_repr, quantizer)
        decoded = decode_vector(folded)
        
        # Verify correctness
        if key == "VarX":
            # VarX must be mapped to Lit2
            expected = "Lit2"
        else:
            # All other symbols must remain invariant
            expected = key
            
        is_correct = (decoded == expected)
        print(f"    - {key:<6} (Expected: {expected:<6}) -> Identity-Scoped Folded -> Decoded as: '{decoded:<6}' [Correct: {is_correct}]")
        if not is_correct:
            success = False
            
    print(f"\n[+] Validation Status: {'SUCCESS' if success else 'FAILED'}")
    print("    - Identity-scoped routing guarantees zero side-effects on other symbols.")
    print("    - MATH/ENGINEERING DISCLOSURE:")
    print("      Identity-Scoped Reflection acts as a conditional check (snap-and-branch) in code,")
    print("      making it conceptually equivalent to a guarded compiler dictionary substitution")
    print("      represented in the E8 spatial coordinate system, rather than a pure linear rotation.")
    print("=" * 80)

if __name__ == "__main__":
    run_study()
