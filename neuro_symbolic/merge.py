import torch
import math
from typing import Dict, List, Any, Callable

def slerp(v0: torch.Tensor, v1: torch.Tensor, t: float, dot_threshold: float = 0.9995) -> torch.Tensor:
    """
    Spherical Linear Interpolation (SLERP) between two tensors v0 and v1.
    Preserves the geometric properties and magnitude of the spherical manifold.
    """
    # Normalize inputs to unit length
    v0_norm = v0 / (v0.norm(dim=-1, keepdim=True) + 1e-8)
    v1_norm = v1 / (v1.norm(dim=-1, keepdim=True) + 1e-8)

    # Compute the cosine of the angle between vectors
    dot = (v0_norm * v1_norm).sum(dim=-1, keepdim=True)

    # The fallback to linear interpolation (collinear rows -> sin(theta)=0 ->
    # division by zero) must be decided PER ROW, not via a single global
    # dot.mean() check on the whole tensor. Real bug found merging two real
    # checkpoints: a batched weight matrix can have some rows exactly
    # identical (e.g. a rarely-used embedding row neither branch ever
    # updated, dot=1 exactly) while other rows have genuinely diverged. The
    # old global check let a low *average* dot push the spherical formula
    # onto those dot=1 rows too, producing 0/0 = NaN for them specifically.
    lerp_fallback = (1 - t) * v0 + t * v1

    dot_clamped = torch.clamp(dot, -1.0, 1.0)
    theta = torch.acos(dot_clamped)
    sin_theta = torch.sin(theta)
    # Avoid the division itself producing NaN/Inf for near-collinear rows -
    # the result there is masked out by torch.where below anyway, but a
    # non-finite intermediate would still poison autograd if this is ever
    # used inside a backward pass.
    sin_theta_safe = torch.where(sin_theta.abs() > 1e-6, sin_theta, torch.ones_like(sin_theta))

    scale0 = torch.sin((1 - t) * theta) / sin_theta_safe
    scale1 = torch.sin(t * theta) / sin_theta_safe
    spherical = scale0 * v0 + scale1 * v1

    is_collinear = (dot > dot_threshold) | (sin_theta.abs() <= 1e-6)
    return torch.where(is_collinear, lerp_fallback, spherical)

def scale_aware_slerp(v0: torch.Tensor, v1: torch.Tensor, t: float, dot_threshold: float = 0.9995) -> torch.Tensor:
    """
    SLERP variant that fixes a real ambiguity in slerp() above: when
    ||v0|| != ||v1||, slerp()'s "res = scale0*v0 + scale1*v1" blends
    direction-derived coefficients with the ORIGINAL (un-normalized)
    vectors, so the result's magnitude isn't well-defined by the geometry -
    it's some uncontrolled mix. This explicitly decomposes each row into
    (unit direction, magnitude), interpolates direction via the standard
    geodesic on the unit sphere (always well-defined, exact unit-norm
    output), and interpolates magnitude separately (linearly), then
    recombines.

    This is the actually-useful idea found in a published "Oct-SLERP"
    technique (direction/magnitude decomposition) - NOT its "octonion
    algebra" framing, which on inspection does not change the interpolated
    output at all: the octonion multiply/conjugate "holo_loss" check it
    advertises as a "provable guarantee" is tautologically zero for any
    unit-norm vector (a*conj(a) = |a|^2 = 1 is a general identity of normed
    division algebras, true regardless of whether the merge is good), so
    it verifies a property that's automatic after normalization, not
    something specific to octonions or to this merge.
    """
    norm0 = v0.norm(dim=-1, keepdim=True) + 1e-12
    norm1 = v1.norm(dim=-1, keepdim=True) + 1e-12
    d0 = v0 / norm0
    d1 = v1 / norm1

    dot = (d0 * d1).sum(dim=-1, keepdim=True).clamp(-1.0, 1.0)
    merged_norm = (1 - t) * norm0 + t * norm1

    # Per-row fallback, not a global dot.mean() check - see slerp() for why
    # (the same real bug applies here: identical rows mixed with diverged
    # ones in the same tensor would otherwise hit 0/0 = NaN on the identical
    # rows whenever enough other rows pull the global mean below threshold).
    lerp_direction = (1 - t) * d0 + t * d1
    lerp_direction = lerp_direction / (lerp_direction.norm(dim=-1, keepdim=True) + 1e-12)
    lerp_fallback = lerp_direction * merged_norm

    theta = torch.acos(dot)
    sin_theta = torch.sin(theta)
    sin_theta_safe = torch.where(sin_theta.abs() > 1e-6, sin_theta, torch.ones_like(sin_theta))
    scale0 = torch.sin((1 - t) * theta) / sin_theta_safe
    scale1 = torch.sin(t * theta) / sin_theta_safe
    spherical = (scale0 * d0 + scale1 * d1) * merged_norm

    is_collinear = (dot > dot_threshold) | (sin_theta.abs() <= 1e-6)
    return torch.where(is_collinear, lerp_fallback, spherical)

def ties_merge_weights(base_w: torch.Tensor, model_w_list: List[torch.Tensor], threshold: float = 0.2, drop_prob: float = 0.1) -> torch.Tensor:
    """
    TIES-Merging with DARE (Drop and Rescale) for a single weight tensor.
    Resolves parameter interference across multiple checkpoints.
    """
    # 1. Compute Deltas from base
    deltas = [w - base_w for w in model_w_list]
    
    # 2. DARE: Drop parameter differences and rescale
    if drop_prob > 0.0:
        mask_deltas = []
        scale = 1.0 / (1.0 - drop_prob)
        for delta in deltas:
            # Mask out values with drop_prob probability
            mask = (torch.rand_like(delta) > drop_prob).float()
            mask_deltas.append(delta * mask * scale)
        deltas = mask_deltas

    # 3. TIES - Trim: keep only top (1-threshold) values by magnitude
    trimmed_deltas = []
    for delta in deltas:
        flat_delta = delta.flatten()
        k = int(flat_delta.numel() * (1 - threshold))
        if k > 0:
            topk_vals, _ = torch.topk(flat_delta.abs(), k)
            min_val = topk_vals[-1]
            trimmed = torch.where(delta.abs() >= min_val, delta, torch.zeros_like(delta))
        else:
            trimmed = torch.zeros_like(delta)
        trimmed_deltas.append(trimmed)

    # 4. TIES - Elect Sign: find dominant direction for each parameter
    stacked_deltas = torch.stack(trimmed_deltas, dim=0) # (num_models, *weight_shape)
    signs = torch.sign(stacked_deltas)
    
    # Sum of signs weighted by magnitude
    sign_sum = (signs * stacked_deltas.abs()).sum(dim=0)
    elected_sign = torch.sign(sign_sum)
    
    # 5. TIES - Disjoint Merge: average deltas that align with the elected sign
    aligned_mask = (signs == elected_sign.unsqueeze(0))
    sum_deltas = (stacked_deltas * aligned_mask.float()).sum(dim=0)
    count_deltas = aligned_mask.float().sum(dim=0)
    
    # Avoid divide by zero
    merged_delta = torch.where(count_deltas > 0, sum_deltas / count_deltas, torch.zeros_like(sum_deltas))
    
    return base_w + merged_delta

def out_of_core_merge(base_path: str, model_paths: List[str], output_path: str, merge_type: str = "slerp", t: float = 0.5, ties_threshold: float = 0.2, ties_drop_prob: float = 0.1):
    """
    Simulates out-of-core model merging by loading and merging weights layer-by-layer (sequentially),
    instantly unloading processed tensors to respect memory limits.
    """
    # 1. Load keys from base state dict
    base_state = torch.load(base_path, weights_only=True)
    all_keys = list(base_state.keys())
    
    # We will write the merged state dict incrementally.
    # To simulate writing to disk piecemeal, we will construct the dict one key at a time,
    # and delete keys from memory.
    merged_state = {}
    
    # 2. Sequential merging layer by layer
    for key in all_keys:
        # Load this key's tensor from all models
        base_tensor = base_state[key].float()
        
        # Load the key from other checkpoints sequentially
        model_tensors = []
        for path in model_paths:
            m_state = torch.load(path, weights_only=True)
            model_tensors.append(m_state[key].float())
            del m_state # force garbage collection of other model state dictionary
            
        if merge_type == "slerp":
            assert len(model_tensors) == 1, "SLERP operates on exactly two model paths (base vs model)."
            merged_tensor = slerp(base_tensor, model_tensors[0], t)
        elif merge_type == "scale_aware_slerp":
            assert len(model_tensors) == 1, "scale_aware_slerp operates on exactly two model paths (base vs model)."
            merged_tensor = scale_aware_slerp(base_tensor, model_tensors[0], t)
        elif merge_type == "ties":
            merged_tensor = ties_merge_weights(base_tensor, model_tensors, threshold=ties_threshold, drop_prob=ties_drop_prob)
        else:
            # Simple linear blend fallback
            merged_tensor = (1.0 - t) * base_tensor + t * sum(model_tensors) / len(model_tensors)
            
        # Cast back to base datatype
        merged_state[key] = merged_tensor.to(base_state[key].dtype)
        
        # Clear base reference for this key
        base_state[key] = None
        
    # Save the complete merged state dict
    torch.save(merged_state, output_path)
    return output_path
