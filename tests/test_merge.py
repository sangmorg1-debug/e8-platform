import torch
import os
import pytest
from neuro_symbolic.merge import slerp, scale_aware_slerp, ties_merge_weights, out_of_core_merge

def test_slerp():
    # Make two orthogonal unit vectors
    v0 = torch.tensor([1.0, 0.0, 0.0])
    v1 = torch.tensor([0.0, 1.0, 0.0])

    # Midpoint slerp
    res = slerp(v0, v1, 0.5)

    # Norm of result should still be 1.0 (spherical property)
    assert torch.allclose(res.norm(), torch.tensor(1.0))
    # Midpoint between (1,0,0) and (0,1,0) is (1/sqrt(2), 1/sqrt(2), 0)
    expected = torch.tensor([1.0 / math.sqrt(2), 1.0 / math.sqrt(2), 0.0])
    assert torch.allclose(res, expected, atol=1e-5)

import math

def test_scale_aware_slerp_matches_plain_slerp_when_norms_equal():
    # When ||v0|| == ||v1||, scale_aware_slerp should agree with slerp() -
    # the magnitude ambiguity slerp() has only matters when norms differ.
    v0 = torch.tensor([1.0, 0.0, 0.0])
    v1 = torch.tensor([0.0, 1.0, 0.0])
    assert torch.allclose(scale_aware_slerp(v0, v1, 0.5), slerp(v0, v1, 0.5), atol=1e-5)

def test_scale_aware_slerp_preserves_norm_for_orthogonal_unequal_magnitude_vectors():
    # The actual bug being fixed: plain slerp() blends direction-derived
    # coefficients with the ORIGINAL (unequal) magnitude vectors, giving an
    # uncontrolled result norm. scale_aware_slerp should instead produce the
    # geometrically sensible linear blend of the two magnitudes (3.0 here),
    # not something smaller (collapsed) or undefined.
    v0 = torch.tensor([2.0, 0.0, 0.0])   # norm 2
    v1 = torch.tensor([0.0, 4.0, 0.0])   # norm 4, orthogonal to v0
    res = scale_aware_slerp(v0, v1, 0.5)
    expected_norm = 0.5 * 2.0 + 0.5 * 4.0  # linear blend of magnitudes = 3.0
    assert torch.allclose(res.norm(), torch.tensor(expected_norm), atol=1e-4)

def test_scale_aware_slerp_boundary_conditions():
    v0 = torch.tensor([2.0, 1.0, 0.0])
    v1 = torch.tensor([0.0, 1.0, 3.0])
    assert torch.allclose(scale_aware_slerp(v0, v1, 0.0), v0, atol=1e-4)
    assert torch.allclose(scale_aware_slerp(v0, v1, 1.0), v1, atol=1e-4)

def test_slerp_handles_mixed_identical_and_diverged_rows_without_nan():
    """Real bug found merging two real checkpoints: when a batched tensor
    has SOME rows exactly identical (dot=1 exactly - e.g. an unused
    embedding row that never got a gradient update in either branch) and
    OTHER rows genuinely diverged, slerp()'s fallback check used a single
    GLOBAL dot.mean() threshold for the whole tensor. If enough other rows
    diverge, the mean drops below threshold and the spherical formula gets
    applied even to the dot=1 rows, where theta=0 and sin(theta)=0 -> 0/0
    division -> NaN. The fallback must be decided PER ROW, not globally."""
    v0 = torch.randn(20, 8)
    v1 = v0.clone()
    # Diverge most rows enough that the GLOBAL mean dot drops well below
    # the 0.9995 threshold, while leaving a few rows exactly identical.
    v1[:15] = torch.randn(15, 8)
    identical_rows = slice(15, 20)

    res = slerp(v0, v1, 0.5)
    assert not torch.isnan(res).any(), "identical rows must not produce NaN just because other rows diverged"
    # Rows that were exactly identical (dot=1) should interpolate to themselves.
    assert torch.allclose(res[identical_rows], v0[identical_rows], atol=1e-4)

def test_scale_aware_slerp_handles_mixed_identical_and_diverged_rows_without_nan():
    v0 = torch.randn(20, 8)
    v1 = v0.clone()
    v1[:15] = torch.randn(15, 8)
    identical_rows = slice(15, 20)

    res = scale_aware_slerp(v0, v1, 0.5)
    assert not torch.isnan(res).any()
    assert torch.allclose(res[identical_rows], v0[identical_rows], atol=1e-4)

def test_ties_merge():
    base = torch.tensor([1.0, 1.0, 1.0])
    # Deltas from base:
    # Model 1: delta = [+0.5, -0.2, 0.0]
    # Model 2: delta = [+0.6, +0.1, -0.4]
    m1 = torch.tensor([1.5, 0.8, 1.0])
    m2 = torch.tensor([1.6, 1.1, 0.6])
    
    # Merge with low threshold (keep all) and drop_prob = 0
    merged = ties_merge_weights(base, [m1, m2], threshold=0.0, drop_prob=0.0)
    
    # Signs of deltas:
    # Coord 0: +0.5, +0.6 -> sign +1 (elected). Average delta = (0.5+0.6)/2 = 0.55. Merged = 1.55
    # Coord 1: -0.2, +0.1 -> sign -1 (elected since -0.2 absolute > 0.1). Average of aligned (-0.2 only) = -0.2. Merged = 0.8
    # Coord 2: 0.0, -0.4 -> sign -1 (elected). Average = -0.4. Merged = 0.6
    assert torch.allclose(merged, torch.tensor([1.55, 0.8, 0.6]), atol=1e-4)

def test_out_of_core_merge(tmp_path):
    # Save mock state dicts
    base_dict = {"weight": torch.tensor([1.0, 1.0]), "bias": torch.tensor([0.0])}
    m1_dict = {"weight": torch.tensor([1.5, 2.0]), "bias": torch.tensor([0.5])}
    
    base_file = os.path.join(tmp_path, "base.pt")
    m1_file = os.path.join(tmp_path, "m1.pt")
    out_file = os.path.join(tmp_path, "out.pt")
    
    torch.save(base_dict, base_file)
    torch.save(m1_dict, m1_file)
    
    out_of_core_merge(base_file, [m1_file], out_file, merge_type="linear", t=0.5)
    
    assert os.path.exists(out_file)
    merged_dict = torch.load(out_file, weights_only=True)
    
    # check keys
    assert "weight" in merged_dict
    assert "bias" in merged_dict
    
    # 0.5 * base + 0.5 * m1
    assert torch.allclose(merged_dict["weight"], torch.tensor([1.25, 1.5]))
    assert torch.allclose(merged_dict["bias"], torch.tensor([0.25]))
