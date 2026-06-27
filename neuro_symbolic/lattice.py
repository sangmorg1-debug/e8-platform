import torch
import torch.nn as nn
import torch.nn.functional as F
import itertools
from typing import Dict, List, Any, Tuple

# Cache for Hadamard matrices
_HADAMARD_CACHE = {}

def get_hadamard_matrix(n: int, device=None, dtype=torch.float32) -> torch.Tensor:
    """
    Returns a normalized orthogonal Hadamard matrix of size n x n.
    n must be a power of 2.
    """
    cache_key = (n, dtype)
    if cache_key not in _HADAMARD_CACHE:
        # Check power of 2
        if (n & (n - 1)) != 0 or n <= 0:
            raise ValueError(f"Hadamard dimension must be a power of 2, got {n}")
        
        # Recursive construction
        def _build(size: int) -> torch.Tensor:
            if size == 1:
                return torch.tensor([[1.0]], dtype=torch.float64)
            H_half = _build(size // 2)
            top = torch.cat([H_half, H_half], dim=1)
            bottom = torch.cat([H_half, -H_half], dim=1)
            return torch.cat([top, bottom], dim=0)
        
        H = _build(n)
        # Normalize to preserve vector length (orthogonal matrix)
        H_normalized = H / (n ** 0.5)
        _HADAMARD_CACHE[cache_key] = H_normalized.to(dtype)
        
    mat = _HADAMARD_CACHE[cache_key]
    if device is not None:
        mat = mat.to(device)
    return mat

def hadamard_rotation(x: torch.Tensor) -> torch.Tensor:
    """
    Applies a Hadamard rotation to the input tensor x to spread activation energy.
    Assumes the last dimension is a power of 2.
    """
    d = x.shape[-1]
    H = get_hadamard_matrix(d, device=x.device, dtype=x.dtype)
    return x @ H

def generate_e8_roots(device=None) -> torch.Tensor:
    """
    Generates all 240 root vectors of the E8 lattice in R^8.
    All roots have squared norm of 2.
    
    1. 112 vectors of type: (plus/minus 1, plus/minus 1, 0, 0, 0, 0, 0, 0) and permutations.
    2. 128 vectors of type: (plus/minus 0.5, plus/minus 0.5, ..., plus/minus 0.5) with an even number of minuses.
    """
    roots = []
    
    # 1. Coordinate type (plus/minus 1, plus/minus 1, 0, 0, 0, 0, 0, 0)
    for indices in itertools.combinations(range(8), 2):
        for signs in itertools.product([-1.0, 1.0], repeat=2):
            vec = [0.0] * 8
            vec[indices[0]] = signs[0]
            vec[indices[1]] = signs[1]
            roots.append(vec)
            
    # 2. Coordinate type (plus/minus 0.5, ..., plus/minus 0.5) with even minus signs
    for signs in itertools.product([-0.5, 0.5], repeat=8):
        minus_count = sum(1 for s in signs if s < 0)
        if minus_count % 2 == 0:
            roots.append(list(signs))
            
    return torch.tensor(roots, dtype=torch.float32, device=device)

class E8LatticeQuantizer:
    """
    Quantizes 8-dimensional vectors to the E8 lattice using the Conway-Sloane algorithm
    with Relaxed Parity on Coset 2.
    """
    def __init__(self, device=None):
        self.device = device
        # Cache E8 roots
        self.roots = generate_e8_roots(device=device)

    def conway_sloane_quantize(self, x: torch.Tensor) -> torch.Tensor:
        """
        Quantizes x (batch_shape, 8) to the nearest E8 lattice point.
        """
        assert x.shape[-1] == 8, "Conway-Sloane E8 algorithm operates in 8-dimensional spaces."
        
        shape = x.shape
        x_flat = x.view(-1, 8)
        
        # --- Evaluate Coset 1 (D8 lattice: integer coordinates with even sum) ---
        y1 = torch.round(x_flat)
        sum_y1 = y1.sum(dim=-1)
        parity1 = (sum_y1 % 2).to(torch.int32)
        
        # Correction for odd parity: flip coordinate that is farthest from round value
        diffs = (x_flat - y1).abs()
        max_idx = diffs.argmax(dim=-1)
        
        # Create mask for correction
        y1_corrected = y1.clone()
        row_indices = torch.arange(x_flat.size(0), device=x.device)
        
        # Direction to flip: if x[i] > y1[i], add 1, else subtract 1
        flip_dir = torch.where(x_flat[row_indices, max_idx] > y1[row_indices, max_idx], 1.0, -1.0)
        # Apply flip only where parity1 is odd (i.e. parity1 == 1)
        y1_corrected[row_indices, max_idx] += parity1.float() * flip_dir
        
        # --- Evaluate Coset 2 (Half-integer: Relaxed Parity) ---
        # Subtract 0.5, round to nearest integer, add 0.5 back
        y2 = torch.round(x_flat - 0.5) + 0.5
        
        # --- Selection: Pick candidate with smaller squared Euclidean distance ---
        dist1 = (x_flat - y1_corrected).pow(2).sum(dim=-1)
        dist2 = (x_flat - y2).pow(2).sum(dim=-1)
        
        selected = torch.where((dist1 < dist2).unsqueeze(-1), y1_corrected, y2)
        return selected.view(shape)

    def snap_to_e8_root(self, x: torch.Tensor) -> torch.Tensor:
        """
        Projects an arbitrary 8-dimensional vector to the closest of the 240 E8 roots.
        """
        shape = x.shape
        x_flat = x.view(-1, 8)
        
        # Compute cosine similarity or dot product with all 240 roots (roots are normalized to length sqrt(2))
        # Since all roots have norm^2 = 2, minimizing Euclidean distance is equivalent to maximizing dot product
        dots = x_flat @ self.roots.t() # (batch_size, 240)
        best_root_idx = dots.argmax(dim=-1)
        
        best_roots = self.roots[best_root_idx]
        return best_roots.view(shape)

class ResonanceFolding:
    """
    Implements Weyl/Coxeter reflection groups (Resonance Folding) for E8-discretized representations
    of JSON-structured lambda Abstract Syntax Trees (ASTs).
    """
    def __init__(self, device=None):
        self.roots = generate_e8_roots(device=device)

    def reflect(self, v: torch.Tensor, root: Any) -> torch.Tensor:
        """
        Reflects vector v across the hyperplane orthogonal to a root vector.
        root can be an integer index in self.roots, or a custom tensor.
        s_r(v) = v - <v, r> * r
        """
        if isinstance(root, int):
            r = self.roots[root]
        else:
            r = root
        dot = (v * r).sum(dim=-1, keepdim=True)
        return v - dot * r

    def folding_rotation(self, v: torch.Tensor, root_inputs: List[Any]) -> torch.Tensor:
        """
        Applies a sequence of reflections (a Weyl group element) to vector v.
        Permutes/rotates the structural logic representation.
        """
        out = v.clone()
        for root in root_inputs:
            out = self.reflect(out, root)
        return out

    def identity_scoped_folding_rotation(
        self, v: torch.Tensor, root_inputs: List[Any], 
        target_repr: torch.Tensor, quantizer: Any
    ) -> torch.Tensor:
        """
        Identity-Scoped Reflection: Applies a sequence of reflections to vector v
        only if it decodes to target_repr, avoiding global coordinate collisions.
        
        NOTE: This introduces a snap-and-branch step, making it computationally a
        guarded dictionary substitution represented in the E8 spatial coordinate system,
        rather than a pure, linear coordinate reflection.
        """
        # Snap vector using quantizer
        snapped = quantizer.conway_sloane_quantize(v)
        # Check if matched target_repr (within tolerance)
        is_target = torch.all(torch.abs(snapped - target_repr) < 1e-4, dim=-1)
        
        # Compute reflected sequence
        reflected = v.clone()
        for root in root_inputs:
            reflected = self.reflect(reflected, root)
            
        # Select conditionally
        if v.dim() == 1:
            return reflected if is_target.item() else v
        else:
            return torch.where(is_target.unsqueeze(-1), reflected, v)

class MultiE8LatticeQuantizer:
    """
    Quantizes higher-dimensional vectors (e.g. 16D, 32D) to the E8^k lattice
    by performing block-wise Conway-Sloane snapping on 8D subspaces.
    """
    def __init__(self, dim: int, device=None):
        assert dim % 8 == 0, "Dimension must be a multiple of 8 for Multi-E8 quantization."
        self.dim = dim
        self.device = device
        self.base_quantizer = E8LatticeQuantizer(device=device)

    def conway_sloane_quantize(self, x: torch.Tensor) -> torch.Tensor:
        shape = x.shape
        # Flatten everything except the last dimension, then split into 8D blocks
        x_flat = x.view(-1, self.dim)
        
        # Reshape to (-1, 8) to process all blocks concurrently
        x_blocks = x_flat.view(-1, 8)
        quantized_blocks = self.base_quantizer.conway_sloane_quantize(x_blocks)
        
        # Reshape back to original shape
        return quantized_blocks.view(shape)

def encode_json_ast_node(node_type: str, value: Any, quantizer: Any) -> torch.Tensor:
    """
    Encodes a JSON AST node (type and value) to a stable high-dimensional vector,
    then quantizes it using the provided E8 or MultiE8 quantizer.
    """
    # Determine the dimension from the quantizer
    dim = getattr(quantizer, 'dim', 8)
    
    # Deterministic hashing of node type and value to dim float coordinates
    import hashlib
    seed_str = f"{node_type}:{str(value)}"
    
    # Generate enough hash bytes for dim dimensions (each dim needs 4 bytes)
    coords = []
    # Loop to generate multiple hashes if dim > 8
    num_hashes = (dim + 7) // 8
    h_bytes = b""
    for i in range(num_hashes):
        h_bytes += hashlib.sha256(f"{seed_str}:{i}".encode('utf-8')).digest()
        
    for i in range(dim):
        val = int.from_bytes(h_bytes[i*4:(i+1)*4], byteorder='big', signed=True)
        coords.append(float(val) / (2**31 - 1)) # Normalize to [-1, 1]
        
    vec = torch.tensor(coords, dtype=torch.float32)
    # Put on same device as quantizer roots if available
    if hasattr(quantizer, 'base_quantizer'):
        vec = vec.to(quantizer.base_quantizer.roots.device)
    elif hasattr(quantizer, 'roots'):
        vec = vec.to(quantizer.roots.device)
        
    return quantizer.conway_sloane_quantize(vec)
