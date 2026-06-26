import torch
import pytest
from neuro_symbolic.quantization import BitEmbedding

def test_bit_embedding_correctness():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    num_embeddings = 32
    embedding_dim = 16
    
    # Create BitEmbedding layer
    layer = BitEmbedding(num_embeddings, embedding_dim, padding_idx=0).to(device)
    
    # Assert padding index is initialized to 0
    assert torch.all(layer.weight[0] == 0.0)
    
    # Test lambda_t = 0.0 (continuous blending mode)
    layer.set_lambda(0.0)
    input_ids = torch.tensor([1, 2, 3, 0], dtype=torch.long, device=device)
    out = layer(input_ids)
    
    # When lambda_t = 0.0, the effective weight is exactly layer.weight (no quantization blending offset)
    expected_out = torch.nn.functional.embedding(input_ids, layer.weight, padding_idx=0)
    assert torch.allclose(out, expected_out, atol=1e-6)
    
    # Test lambda_t = 1.0 (fully quantized mode)
    layer.set_lambda(1.0)
    out_quant = layer(input_ids)
    
    # The output should be quantized
    # Re-extract quantized weight
    w_quant, scale = layer.quantize_embeddings()
    expected_out_quant = torch.nn.functional.embedding(input_ids, w_quant, padding_idx=0)
    assert torch.allclose(out_quant, expected_out_quant, atol=1e-6)
    
    # Verify that padding_idx remains zero
    assert torch.all(out_quant[3] == 0.0)
    
    # Test STE gradient flow (wrt latent weights)
    layer.weight.grad = None
    out_quant = layer(input_ids)
    loss = out_quant.sum()
    loss.backward()
    
    # Gradient should flow to layer.weight and should not be None
    assert layer.weight.grad is not None
    assert layer.weight.grad[0].sum() == 0.0 # padding index should receive 0 gradient in PyTorch standard embedding
    assert layer.weight.grad[1].abs().sum() > 0.0
