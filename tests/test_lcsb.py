import torch
import torch.nn as nn
import pytest

from neuro_symbolic.lcsb import LCSBBlockWrapper, apply_lcsb_wrappers, set_active_lcsb_block

class SimpleResidualBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        
    def forward(self, x):
        # standard residual block: y = x + linear(x)
        return x + self.linear(x)

class ToyTransformer(nn.Module):
    def __init__(self, dim, num_layers):
        super().__init__()
        self.layers = nn.ModuleList([SimpleResidualBlock(dim) for _ in range(num_layers)])
        
    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

def test_lcsb_gradient_detachment_toy():
    dim = 8
    num_layers = 4
    model = ToyTransformer(dim, num_layers)
    
    # Wrap model layers with LCSB
    wrappers = apply_lcsb_wrappers(model)
    assert len(wrappers) == num_layers
    
    # Activate layer 1 (index 1), deactivate all others (0, 2, 3)
    set_active_lcsb_block(wrappers, active_idx=1)
    
    # Verify flags
    assert wrappers[0].is_active is False
    assert wrappers[1].is_active is True
    assert wrappers[2].is_active is False
    assert wrappers[3].is_active is False
    
    # Input x with requires_grad=True
    x = torch.randn(2, dim, requires_grad=True)
    
    # Forward pass
    out = model(x)
    
    # Loss
    loss = out.sum()
    loss.backward()
    
    # Assertions on gradients
    # Inactive layer 0 parameters should have no gradients
    assert wrappers[0].layer.linear.weight.grad is None
    assert wrappers[0].layer.linear.bias.grad is None
    
    # Active layer 1 parameters should have gradients
    assert wrappers[1].layer.linear.weight.grad is not None
    assert wrappers[1].layer.linear.bias.grad is not None
    assert wrappers[1].layer.linear.weight.grad.abs().sum() > 0
    
    # Inactive layers 2 and 3 parameters should have no gradients
    assert wrappers[2].layer.linear.weight.grad is None
    assert wrappers[2].layer.linear.bias.grad is None
    assert wrappers[3].layer.linear.weight.grad is None
    assert wrappers[3].layer.linear.bias.grad is None
    
    # Gradient of input x should be non-zero (proving flow through residual path)
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
    
    # Gradient of input x should match the gradient of a model with bypassed blocks
    # mathematically, y = x_1 + layer_1(x_1) where x_1 is just x (since layer 0 is identity for grads)
    # and out = y (since layers 2 and 3 are identities for grads).
    # So out = x + linear_0(x).detach() + linear_1(x + linear_0(x).detach()) + ...
    # Let's verify gradient values are mathematically consistent.
    
def test_lcsb_switching_blocks():
    dim = 8
    num_layers = 3
    model = ToyTransformer(dim, num_layers)
    wrappers = apply_lcsb_wrappers(model)
    
    # Cycle active block
    for active_idx in range(num_layers):
        set_active_lcsb_block(wrappers, active_idx)
        x = torch.randn(2, dim)
        
        # Reset grads
        for w in wrappers:
            if w.layer.linear.weight.grad is not None:
                w.layer.linear.weight.grad.zero_()
                w.layer.linear.bias.grad.zero_()
                
        out = model(x)
        loss = out.sum()
        loss.backward()
        
        # Check active
        for idx, w in enumerate(wrappers):
            grad_w = w.layer.linear.weight.grad
            if idx == active_idx:
                assert grad_w is not None and grad_w.abs().sum() > 0
            else:
                assert grad_w is None or grad_w.abs().sum() == 0
