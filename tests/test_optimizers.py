import torch
import torch.nn as nn
from neuro_symbolic.optimizers import (
    stochastic_rounding,
    StochasticAdamW,
    QGaLoreOptimizer,
    BAdamOptimizer,
    BREADOptimizer,
    BlockCyclingOptimizer,
    register_layer_wise_optimizer_hooks,
    register_block_cycling_hooks,
)

def test_stochastic_rounding():
    torch.manual_seed(42)
    x = torch.tensor([1.2, 2.5, 3.8])
    # For scale = 1.0, 1.2 rounds to 1 or 2, 2.5 to 2 or 3, 3.8 to 3 or 4
    # Run multiple times to verify expected mean is close to x
    runs = 1000
    sums = torch.zeros_like(x)
    for _ in range(runs):
        sums += stochastic_rounding(x, scale=1.0)
    mean = sums / runs
    assert torch.allclose(mean, x, atol=0.05)

def test_badam_optimizer():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.ReLU(),
        nn.Linear(10, 2)
    )
    optimizer = BAdamOptimizer(model.parameters(), lr=1e-2)
    
    # Target parameter blocks
    layer1 = list(model[0].parameters())
    layer2 = list(model[2].parameters())
    
    # Activate layer1 only
    optimizer.set_active_params(layer1)
    
    # Mock loss and backward pass
    inputs = torch.randn(5, 10)
    outputs = model(inputs)
    loss = outputs.sum()
    loss.backward()
    
    # Store old weights
    old_l1_w = layer1[0].clone()
    old_l2_w = layer2[0].clone()
    
    optimizer.step()
    
    # Layer 1 should have changed, Layer 2 should be unchanged (since inactive)
    assert not torch.equal(layer1[0], old_l1_w)
    assert torch.equal(layer2[0], old_l2_w)

def test_bread_optimizer():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 2)
    )
    # Using signSGD update for inactive parameters
    optimizer = BREADOptimizer(model.parameters(), lr=1e-2, inactive_lr=1e-4, update_type="signSGD")
    
    layer1 = list(model[0].parameters())
    layer2 = list(model[1].parameters())
    
    optimizer.set_active_params(layer1)
    
    inputs = torch.randn(5, 10)
    outputs = model(inputs)
    loss = outputs.sum()
    loss.backward()
    
    old_l1_w = layer1[0].clone()
    old_l2_w = layer2[0].clone()
    
    optimizer.step()
    
    # Both layers should change since BREAD unfreezes inactive layers and applies signSGD updates
    assert not torch.equal(layer1[0], old_l1_w)
    assert not torch.equal(layer2[0], old_l2_w)

def test_post_accumulate_hooks():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 2)
    )
    optimizers_dict = {
        p: StochasticAdamW([p], lr=1e-2, scale=1e-4)
        for p in model.parameters()
    }
    
    hooks = register_layer_wise_optimizer_hooks(model, optimizers_dict)
    
    inputs = torch.randn(5, 10)
    outputs = model(inputs)
    loss = outputs.sum()
    loss.backward()
    
    # Gradient should have been cleared immediately after accumulation in the backward pass!
    for p in model.parameters():
        assert p.grad is None
        
    # Remove hooks
    for h in hooks:
        h.remove()

def test_block_cycling_optimizer_active_vs_inactive_update():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 2)
    )
    layer1 = list(model[0].parameters())
    layer2 = list(model[1].parameters())

    optimizer = BlockCyclingOptimizer([layer1, layer2], lr=1e-2, inactive_lr=1e-4, update_type="signSGD")
    optimizer.set_active_block(0)  # layer1 active

    inputs = torch.randn(5, 10)
    outputs = model(inputs)
    loss = outputs.sum()
    loss.backward()

    old_l1_w = layer1[0].clone()
    old_l2_w = layer2[0].clone()

    for p in layer1 + layer2:
        optimizer.step_param(p)

    # Both should change (active gets BAdam, inactive gets signSGD landscape correction)
    assert not torch.equal(layer1[0], old_l1_w)
    assert not torch.equal(layer2[0], old_l2_w)

    # Only the active block should have allocated Adam momentum state
    assert layer1[0] in optimizer.state
    assert layer2[0] not in optimizer.state

def test_block_cycling_optimizer_evicts_state_on_switch():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 2)
    )
    layer1 = list(model[0].parameters())
    layer2 = list(model[1].parameters())

    optimizer = BlockCyclingOptimizer([layer1, layer2], lr=1e-2)
    optimizer.set_active_block(0)

    inputs = torch.randn(5, 10)
    loss = model(inputs).sum()
    loss.backward()
    for p in layer1 + layer2:
        optimizer.step_param(p)
        p.grad = None

    # layer1's momentum state exists while it's active...
    assert layer1[0] in optimizer.state

    # ...and is evicted the moment we switch the active block away from it,
    # which is the actual mechanism that bounds optimizer-state VRAM to one
    # block regardless of how many total blocks/layers exist.
    optimizer.set_active_block(1)
    assert layer1[0] not in optimizer.state

def test_block_cycling_optimizer_keeps_active_momentum_state_fp32_for_low_precision_params():
    param = nn.Parameter(torch.randn(4, 4, dtype=torch.bfloat16))
    optimizer = BlockCyclingOptimizer([[param]], lr=1e-2)
    optimizer.set_active_block(0)

    param.grad = torch.randn_like(param)
    optimizer.step_param(param)

    state = optimizer.state[param]
    assert state["exp_avg"].dtype == torch.float32
    assert state["exp_avg_sq"].dtype == torch.float32

def test_register_block_cycling_hooks_clears_grad():
    model = nn.Sequential(
        nn.Linear(10, 10),
        nn.Linear(10, 2)
    )
    layer1 = list(model[0].parameters())
    layer2 = list(model[1].parameters())

    optimizer = BlockCyclingOptimizer([layer1, layer2], lr=1e-2)
    optimizer.set_active_block(0)
    hooks = register_block_cycling_hooks([layer1, layer2], optimizer)

    inputs = torch.randn(5, 10)
    loss = model(inputs).sum()
    loss.backward()

    for p in layer1 + layer2:
        assert p.grad is None

    for h in hooks:
        h.remove()
