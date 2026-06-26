import torch
import torch.nn as nn
import torch.nn.functional as F
from neuro_symbolic.kernels import FusedLinearCrossEntropy, pack_sequences

def test_fused_linear_cross_entropy():
    torch.manual_seed(42)
    B, T, D, V = 2, 8, 16, 32
    x = torch.randn(B, T, D, requires_grad=True)
    targets = torch.randint(0, V, (B, T))
    
    # 1. Standard PyTorch execution
    linear = nn.Linear(D, V, bias=False)
    # Copy weights for equivalence comparison
    fused_layer = FusedLinearCrossEntropy(D, V, bias=False, chunk_size=4)
    with torch.no_grad():
        fused_layer.weight.copy_(linear.weight)
        
    logits_std = linear(x).view(B * T, V)
    loss_std = F.cross_entropy(logits_std, targets.view(B * T))
    loss_std.backward()
    
    grad_x_std = x.grad.clone()
    grad_w_std = linear.weight.grad.clone()
    
    # Reset gradients
    x.grad.zero_()
    
    # 2. Fused Execution
    loss_fused = fused_layer(x, targets)
    loss_fused.backward()
    
    # Check that losses match
    assert torch.allclose(loss_std, loss_fused, atol=1e-5)
    # Check that gradients with respect to input embeddings match
    assert torch.allclose(grad_x_std, x.grad, atol=1e-5)
    # Check that gradients with respect to weights match
    assert torch.allclose(grad_w_std, fused_layer.weight.grad, atol=1e-5)

def test_pack_sequences():
    seq1 = torch.tensor([1, 2, 3])
    seq2 = torch.tensor([4, 5])
    seq3 = torch.tensor([6, 7, 8, 9])
    
    max_len = 5
    packed_ids, mask, bounds = pack_sequences([seq1, seq2, seq3], max_len, pad_token_id=0)
    
    # Sequence 1 (len 3) and Sequence 2 (len 2) sum to 5, which fits perfectly in block 0
    # Sequence 3 (len 4) does not fit, so it goes to block 1 and is padded to 5 with 0
    assert packed_ids.shape == (2, max_len)
    
    # Check block 0 content
    assert torch.equal(packed_ids[0], torch.tensor([1, 2, 3, 4, 5]))
    # Check block 1 content
    assert torch.equal(packed_ids[1], torch.tensor([6, 7, 8, 9, 0]))
    
    # Check block-diagonal mask (tokens in same sequence can attend, but not across sequence boundaries)
    # Block 0 mask (index 0):
    # indices [0, 1, 2] represent seq1, [3, 4] represent seq2
    # So index 0 (seq1) can attend to [0, 1, 2] but not [3, 4]
    assert mask[0, 0, 0] == True
    assert mask[0, 0, 1] == True
    assert mask[0, 0, 3] == False # seq1 cannot attend to seq2
    assert mask[0, 3, 3] == True # seq2 can attend to seq2
    assert mask[0, 3, 2] == False # seq2 cannot attend to seq1
    
    # Block 1 mask (index 1):
    # indices [0, 1, 2, 3] represent seq3, index 4 is padding
    assert mask[1, 0, 0] == True
    assert mask[1, 0, 3] == True
    assert mask[1, 0, 4] == False # seq3 cannot attend to padding
