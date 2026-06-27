import torch
import neuro_symbolic.lattice as lattice
from neuro_symbolic.lattice import (
    get_hadamard_matrix,
    hadamard_rotation,
    generate_e8_roots,
    E8LatticeQuantizer,
    ResonanceFolding,
    encode_json_ast_node,
)

def test_hadamard_matrix():
    n = 8
    H = get_hadamard_matrix(n)
    # Check shape
    assert H.shape == (n, n)
    # Check orthogonality: H^T * H = I
    eye = torch.eye(n)
    prod = H.t() @ H
    assert torch.allclose(prod, eye, atol=1e-5)

def test_hadamard_rotation():
    x = torch.randn(5, 16)
    rotated = hadamard_rotation(x)
    # Norms should be preserved by orthogonal rotation
    assert torch.allclose(x.norm(dim=-1), rotated.norm(dim=-1), atol=1e-5)


def test_hadamard_cache_is_dtype_safe():
    lattice._HADAMARD_CACHE.clear()
    get_hadamard_matrix(8, dtype=torch.bfloat16)

    x = torch.randn(2, 8, dtype=torch.float32)
    rotated = hadamard_rotation(x)

    assert rotated.dtype == torch.float32

def test_generate_e8_roots():
    roots = generate_e8_roots()
    # E8 roots must have exactly 240 minimal vectors
    assert roots.shape == (240, 8)
    # All E8 roots have squared norm equal to exactly 2.0
    sq_norms = roots.pow(2).sum(dim=-1)
    assert torch.allclose(sq_norms, torch.full_like(sq_norms, 2.0))

def test_conway_sloane_quantize():
    quantizer = E8LatticeQuantizer()
    
    # Test point close to an integer coordinate with even sum (Coset 1)
    x1 = torch.tensor([1.1, 1.05, 0.02, 0.0, 0.0, 0.0, 0.0, 0.0]) # sum is 2.17 -> closest even integer sum is 2 (e.g. 1, 1, 0, 0, 0, 0, 0, 0)
    q1 = quantizer.conway_sloane_quantize(x1)
    assert torch.allclose(q1, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    
    # Test point close to a half-integer coordinate (Coset 2)
    # e.g., (0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
    x2 = torch.tensor([0.48, 0.52, 0.49, 0.51, 0.53, 0.47, 0.50, 0.51])
    q2 = quantizer.conway_sloane_quantize(x2)
    assert torch.allclose(q2, torch.tensor([0.5] * 8))

def test_snap_to_e8_root():
    quantizer = E8LatticeQuantizer()
    x = torch.tensor([0.9, 0.8, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0])
    snapped = quantizer.snap_to_e8_root(x)
    # Should snap to root (1, 1, 0, 0, 0, 0, 0, 0)
    assert torch.allclose(snapped, torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert snapped.pow(2).sum() == 2.0

def test_resonance_folding():
    folder = ResonanceFolding()
    # Test vector reflection: reflection of root vector across itself flips its sign
    v = folder.roots[0].clone() # (1, 1, 0, 0, 0, 0, 0, 0)
    reflected = folder.reflect(v, 0)
    assert torch.allclose(reflected, -v)
    
    # Apply Coxeter sequence
    seq = [0, 1, 2]
    out = folder.folding_rotation(v, seq)
    # Should still have norm squared 2.0
    assert torch.allclose(out.pow(2).sum(), torch.tensor(2.0))

def test_json_ast_encoding():
    quantizer = E8LatticeQuantizer()
    q_vec1 = encode_json_ast_node("lambda_expr", "x + y", quantizer)
    q_vec2 = encode_json_ast_node("lambda_expr", "x + y", quantizer)
    q_vec3 = encode_json_ast_node("lambda_expr", "x - y", quantizer)
    
    # Same node type and value must produce identical quantized vector
    assert torch.allclose(q_vec1, q_vec2)
    # Different value should produce different vector
    assert not torch.allclose(q_vec1, q_vec3)
    # Check coords are valid E8 lattice points
    # (i.e. coords are all integers with even sum OR all half-integers)
    is_integers = torch.all(q_vec1 % 1 == 0)
    is_half_integers = torch.all((q_vec1 - 0.5) % 1 == 0)
    assert is_integers or is_half_integers
