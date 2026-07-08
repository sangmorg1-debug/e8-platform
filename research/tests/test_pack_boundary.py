import sys
from pathlib import Path

import torch
import torch.nn as nn
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BitLinear,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
    FusedPacked2BitLinear,
    FusedPackedTernaryLinear,
)
from tests.test_qwen_vram_smoke import TinyQwen
from examples.pack_qwen import save_packed_qwen_model, load_packed_qwen_model


def test_pack_boundary_2bit(tmp_path):
    model = TinyQwen(hidden_size=8, layers=4)
    # Swap layers 1 & 2 to BitLinear
    swap_linear_to_bitlinear(model, exclude_start_layers=1, exclude_end_layers=1)
    set_bitlinear_lambda(model, 1.0)
    
    out_path = tmp_path / "model_2bit.pt"
    
    # Save the model
    save_packed_qwen_model(
        model,
        tokenizer=None,
        out_path=str(out_path),
        device=torch.device("cpu"),
        quantize_embeddings=False,
        bits=2,
        exclude_start_layers=1,
        exclude_end_layers=1,
    )
    
    # Load the model with mocked AutoModelForCausalLM
    with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_from_pretrained:
        # Return a fresh TinyQwen model shell (which starts with normal nn.Linear layers)
        mock_from_pretrained.return_value = TinyQwen(hidden_size=8, layers=4)
        
        reloaded = load_packed_qwen_model(str(out_path), device=torch.device("cpu"))
        
    # Verify loaded model has correct packed layer swaps
    # Layers 0 and 3 should be nn.Linear (untouched)
    # Layers 1 and 2 should be FusedPacked2BitLinear
    for idx in [0, 3]:
        layer = reloaded.model.layers[idx]
        for child in layer.modules():
            assert not isinstance(child, FusedPacked2BitLinear)
            
    # Verify layer 1 and 2 are FusedPacked2BitLinear
    for idx in [1, 2]:
        layer = reloaded.model.layers[idx]
        has_packed = False
        for child in layer.modules():
            if isinstance(child, FusedPacked2BitLinear):
                has_packed = True
        assert has_packed, f"Layer {idx} should have FusedPacked2BitLinear"


def test_pack_boundary_ternary(tmp_path):
    model = TinyQwen(hidden_size=8, layers=4)
    # Swap layers 1 & 2 to BitLinear
    swap_linear_to_bitlinear(model, exclude_start_layers=1, exclude_end_layers=1)
    set_bitlinear_lambda(model, 1.0)
    
    out_path = tmp_path / "model_1bit.pt"
    
    # Save the model
    save_packed_qwen_model(
        model,
        tokenizer=None,
        out_path=str(out_path),
        device=torch.device("cpu"),
        quantize_embeddings=False,
        bits=1,
        exclude_start_layers=1,
        exclude_end_layers=1,
    )
    
    # Load the model with mocked AutoModelForCausalLM
    with patch("transformers.AutoModelForCausalLM.from_pretrained") as mock_from_pretrained:
        mock_from_pretrained.return_value = TinyQwen(hidden_size=8, layers=4)
        
        reloaded = load_packed_qwen_model(str(out_path), device=torch.device("cpu"))
        
    # Verify loaded model has correct packed layer swaps
    # Layers 0 and 3 should be nn.Linear (untouched)
    # Layers 1 and 2 should be FusedPackedTernaryLinear
    for idx in [0, 3]:
        layer = reloaded.model.layers[idx]
        for child in layer.modules():
            assert not isinstance(child, FusedPackedTernaryLinear)
            
    # Verify layer 1 and 2 are FusedPackedTernaryLinear
    for idx in [1, 2]:
        layer = reloaded.model.layers[idx]
        has_packed = False
        for child in layer.modules():
            if isinstance(child, FusedPackedTernaryLinear):
                has_packed = True
        assert has_packed, f"Layer {idx} should have FusedPackedTernaryLinear"
