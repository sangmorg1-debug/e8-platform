import torch
from neuro_symbolic.lattice import generate_e8_roots
from neuro_symbolic.resonance_study import run_study

def test_codebook_orthogonality():
    codebook = {
        "App":   torch.tensor([ 1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "Abs":   torch.tensor([ 1.0, -1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0]),
        "VarX":  torch.tensor([ 0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0]),
        "Lit1":  torch.tensor([ 0.0,  0.0,  1.0, -1.0,  0.0,  0.0,  0.0,  0.0]),
        "Lit2":  torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0]),
        "OpAdd": torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0]),
    }
    keys = list(codebook.keys())
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            k1, k2 = keys[i], keys[j]
            dot = torch.dot(codebook[k1], codebook[k2])
            assert abs(dot.item()) < 1e-6

def test_weyl_reflection_swap():
    roots = generate_e8_roots()
    
    # E8 roots of interest
    u1 = torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    u2 = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    
    # Verify u1 and u2 are indeed in E8 root system
    u1_valid = any(torch.allclose(r, u1) for r in roots)
    u2_valid = any(torch.allclose(r, u2) for r in roots)
    assert u1_valid and u2_valid
    
    # Perform reflection
    def reflect(v, u):
        return v - torch.dot(v, u) * u
        
    v_start = torch.tensor([ 0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0]) # VarX
    v_end = reflect(reflect(v_start, u1), u2)
    expected = torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0]) # Lit2
    
    assert torch.allclose(v_end, expected)
    
    # Verify App is invariant
    v_app = torch.tensor([ 1.0,  1.0,  0.0,  0.0,  0.0,  0.0,  0.0,  0.0])
    v_app_end = reflect(reflect(v_app, u1), u2)
    assert torch.allclose(v_app_end, v_app)

def test_run_study():
    # Smoke test running the study print statement execution
    run_study()

def test_multi_e8_quantizer():
    from neuro_symbolic.lattice import MultiE8LatticeQuantizer
    
    # 16D space: E8 x E8
    quantizer = MultiE8LatticeQuantizer(dim=16)
    
    # Generate random 16D vector
    x = torch.randn(5, 16)
    snapped = quantizer.conway_sloane_quantize(x)
    
    assert snapped.shape == (5, 16)
    # Check that it block-snaps properly (each block is 8D)
    # We can check that snapped blocks sum to integers (or half-integers)
    # Coset 1 has integer sum, Coset 2 has half-integer coordinates
    # Let's verify that coordinate differences are integers or half-integers
    diff = snapped - torch.round(snapped)
    # Check each 8D block independently: each block must be either all integers or all half-integers
    for b in range(2):
        block_diff = diff[:, b*8:(b+1)*8]
        is_int = torch.all(torch.abs(block_diff) < 1e-4, dim=-1)
        is_half = torch.all(torch.abs(torch.abs(block_diff) - 0.5) < 1e-4, dim=-1)
        assert torch.all(is_int | is_half)


def test_identity_scoped_reflections():
    from neuro_symbolic.lattice import ResonanceFolding, E8LatticeQuantizer
    
    reflector = ResonanceFolding()
    quantizer = E8LatticeQuantizer()
    
    # Define targets
    VarX = torch.tensor([ 0.0,  0.0,  1.0,  1.0,  0.0,  0.0,  0.0,  0.0])
    OpAdd = torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0, -1.0,  0.0,  0.0])
    
    # Reflection vectors
    u1 = torch.tensor([0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0])
    u2 = torch.tensor([0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0])
    
    # Apply identity-scoped reflection targeting VarX
    folded_varx = reflector.identity_scoped_folding_rotation(VarX, [u1, u2], VarX, quantizer)
    folded_opadd = reflector.identity_scoped_folding_rotation(OpAdd, [u1, u2], VarX, quantizer)
    
    # VarX should swap to Lit2 (0,0,0,0,1,1,0,0)
    expected_lit2 = torch.tensor([ 0.0,  0.0,  0.0,  0.0,  1.0,  1.0,  0.0,  0.0])
    assert torch.allclose(folded_varx, expected_lit2)
    
    # OpAdd should remain invariant since it is NOT VarX
    assert torch.allclose(folded_opadd, OpAdd)

