import torch
from torch.optim import Optimizer
import torch.nn as nn
from typing import List, Dict, Union, Callable

def stochastic_rounding(x: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """
    Applies uniformly dithered stochastic rounding to the tensor x.
    
    Q_rho(x) = q_{k+1} with probability p = (x - q_k) / scale
               q_k with probability 1 - p
    where scale represents the quantization step (rho).
    """
    scaled = x / scale
    floor = scaled.floor()
    prob = scaled - floor
    rand = torch.rand_like(prob)
    rounded = torch.where(rand < prob, floor + 1, floor)
    return rounded * scale

class StochasticAdamW(Optimizer):
    """
    A variant of AdamW that uses Stochastic Rounding to update weights
    in their native low-precision formats (e.g. INT8 or Ternary simulated weights).
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2, scale=1e-3):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay, scale=scale)
        super(StochasticAdamW, self).__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    state['exp_avg_sq'] = torch.zeros_like(p, memory_format=torch.preserve_format)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1

                # Decay the first and second moment running average coefficient
                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] / bias_correction1
                
                # Compute update
                denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(group['eps'])
                update = -step_size * (exp_avg / denom)

                # Weight decay
                if group['weight_decay'] != 0:
                    p.mul_(1 - group['lr'] * group['weight_decay'])

                # Apply update using Stochastic Rounding
                p.add_(stochastic_rounding(update, group['scale']))

        return loss

class QGaLoreOptimizer(Optimizer):
    """
    Quantized Gradient Low-Rank Projection (Q-GaLore) Optimizer.
    Projects gradients into low-rank subspace, quantization projection matrices,
    and applies Stochastic Rounding updates.
    """
    def __init__(self, params, lr=1e-3, rank=4, svd_update_freq=50, scale=1e-3):
        defaults = dict(lr=lr, rank=rank, svd_update_freq=svd_update_freq, scale=scale)
        super(QGaLoreOptimizer, self).__init__(params, defaults)
        self.proj_P = {}
        self.proj_Q = {}
        self.step_counts = {}

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            rank = group['rank']
            update_freq = group['svd_update_freq']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                if grad.dim() < 2:
                    # Fallback for 1D biases/norms: normal update
                    p.add_(-group['lr'] * grad)
                    continue

                m, n = grad.shape
                r = min(rank, m, n)
                
                # Lazy subspace updates
                pid = id(p)
                if pid not in self.step_counts:
                    self.step_counts[pid] = 0
                
                # Dynamic schedule update: if gradient norm is stable, slow down SVD
                step_count = self.step_counts[pid]
                
                # Perform SVD to get projection matrices
                if pid not in self.proj_P or step_count % update_freq == 0:
                    # Perform SVD on the gradient or weight
                    # For GaLore, SVD is typically done on the weight or running gradient
                    U, S, Vh = torch.linalg.svd(grad, full_matrices=False)
                    # Projection matrices: P (left, m x r), Q (right, n x r)
                    P = U[:, :r]
                    Q = Vh[:r, :].t()
                    
                    # Quantize projection matrices to simulated INT4 format for VRAM savings
                    self.proj_P[pid] = stochastic_rounding(P, scale=0.1) # Simulate INT4 quantization range
                    self.proj_Q[pid] = stochastic_rounding(Q, scale=0.1)
                
                P = self.proj_P[pid]
                Q = self.proj_Q[pid]
                
                # Project gradient to low-rank subspace: G_low = P^T * G * Q
                grad_low = P.t() @ grad @ Q
                
                # Initialize state for low-rank optimizer (AdamW tracking in subspace)
                state = self.state[p]
                if len(state) == 0:
                    state['exp_avg_low'] = torch.zeros_like(grad_low)
                    state['exp_avg_sq_low'] = torch.zeros_like(grad_low)
                    state['step'] = 0
                
                exp_avg_low = state['exp_avg_low']
                exp_avg_sq_low = state['exp_avg_sq_low']
                state['step'] += 1
                
                # In-subspace Adam updates
                beta1, beta2 = 0.9, 0.999
                eps = 1e-8
                exp_avg_low.mul_(beta1).add_(grad_low, alpha=1 - beta1)
                exp_avg_sq_low.mul_(beta2).addcmul_(grad_low, grad_low, value=1 - beta2)
                
                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] / bias_correction1
                denom = (exp_avg_sq_low.sqrt() / (bias_correction2 ** 0.5)).add_(eps)
                update_low = -step_size * (exp_avg_low / denom)
                
                # Back-project update: U = P * U_low * Q^T
                update = P @ update_low @ Q.t()
                
                # Apply stochastic rounding to INT8 parameters
                p.add_(stochastic_rounding(update, group['scale']))
                
                self.step_counts[pid] += 1
                
        return loss

class BAdamOptimizer(Optimizer):
    """
    Block Coordinate Descent Adam (BAdam) Optimizer.
    Optimizes a single block of parameters at a time to reduce VRAM footprint.
    """
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        defaults = dict(lr=lr, betas=betas, eps=eps)
        super(BAdamOptimizer, self).__init__(params, defaults)
        self.active_params = set()

    def set_active_params(self, active_params):
        """Scope the optimizer updates to specific active parameters."""
        self.active_params = set(active_params)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            for p in group['params']:
                # Only update active block parameters
                if p not in self.active_params or p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state['step'] = 0
                    state['exp_avg'] = torch.zeros_like(p)
                    state['exp_avg_sq'] = torch.zeros_like(p)

                exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                state['step'] += 1

                exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                bias_correction1 = 1 - beta1 ** state['step']
                bias_correction2 = 1 - beta2 ** state['step']
                step_size = group['lr'] / bias_correction1
                denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(group['eps'])
                
                p.add_(-step_size * (exp_avg / denom))
        return loss

class BREADOptimizer(Optimizer):
    """
    BREAD (Accelerating Block Coordinate Descent via Landscape Correction) Optimizer.
    Updates the active block with BAdam, and updates the inactive blocks with lightweight signSGD/on-the-fly SGD.
    """
    def __init__(self, params, lr=1e-3, inactive_lr=1e-5, betas=(0.9, 0.999), eps=1e-8, update_type="signSGD"):
        defaults = dict(lr=lr, inactive_lr=inactive_lr, betas=betas, eps=eps, update_type=update_type)
        super(BREADOptimizer, self).__init__(params, defaults)
        self.active_params = set()

    def set_active_params(self, active_params):
        self.active_params = set(active_params)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            beta1, beta2 = group['betas']
            inactive_lr = group['inactive_lr']
            update_type = group['update_type']
            
            for p in group['params']:
                if p.grad is None:
                    continue
                
                if p in self.active_params:
                    # BAdam full update
                    grad = p.grad
                    state = self.state[p]
                    if len(state) == 0:
                        state['step'] = 0
                        state['exp_avg'] = torch.zeros_like(p)
                        state['exp_avg_sq'] = torch.zeros_like(p)

                    exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
                    state['step'] += 1

                    exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

                    bias_correction1 = 1 - beta1 ** state['step']
                    bias_correction2 = 1 - beta2 ** state['step']
                    step_size = group['lr'] / bias_correction1
                    denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(group['eps'])
                    
                    p.add_(-step_size * (exp_avg / denom))
                else:
                    # Landscape expansion: update inactive weights using lightweight optimizer
                    grad = p.grad
                    if update_type == "signSGD":
                        # signSGD update: very memory-efficient, no optimizer states
                        p.add_(torch.sign(grad), alpha=-inactive_lr)
                    else:
                        # on-the-fly SGD update
                        p.add_(grad, alpha=-inactive_lr)
        return loss

class BlockCyclingOptimizer(Optimizer):
    """
    Block-coordinate-descent optimizer that genuinely bounds optimizer-state
    VRAM to a single block, regardless of model depth.

    BREADOptimizer/BAdamOptimizer (above) take an `active_params` set but are
    typically instantiated one-per-parameter with that parameter permanently
    active - which means every parameter's Adam momentum buffers (exp_avg,
    exp_avg_sq) stay resident for the whole run, so optimizer-state memory
    still scales with depth (see benchmarks/scaling_test.py). This class
    fixes that: it owns every block's parameters in one shared `self.state`
    dict, and `set_active_block` explicitly deletes the *previous* active
    block's momentum buffers before the new block can allocate its own. Only
    one block's worth of Adam state is ever resident at a time.

    Updates are applied per-parameter via `step_param`, called from a
    post-accumulate-grad hook the instant that parameter's gradient is
    ready - active blocks get a full BAdam update (state allocated lazily),
    inactive blocks get a stateless signSGD/SGD landscape-correction update
    (BREAD), matching the original optimizers' semantics.
    """
    def __init__(self, blocks: List[List[nn.Parameter]], lr: float = 1e-3, inactive_lr: float = 1e-5,
                 betas=(0.9, 0.999), eps: float = 1e-8, update_type: str = "signSGD"):
        self.blocks = [list(block) for block in blocks]
        all_params = [p for block in self.blocks for p in block]
        defaults = dict(lr=lr, inactive_lr=inactive_lr, betas=betas, eps=eps, update_type=update_type)
        super().__init__(all_params, defaults)

        self._param_to_block_idx = {}
        for block_idx, block in enumerate(self.blocks):
            for p in block:
                self._param_to_block_idx[p] = block_idx

        self.active_block_idx = 0

    def set_active_block(self, idx: int):
        """Switches the active block, evicting the previous block's momentum state.

        Uses explicit CUDA storage eviction (.untyped_storage().resize_(0)) before
        dropping the Python reference, rather than relying on GC to release momentum
        tensors.

        On CUDA, `del self.state[p]` alone only drops the Python refcount.  The
        underlying device memory is returned to the caching allocator only once the
        refcount reaches zero, which may lag by one or more GC collection cycles and
        produce a hard CPU/GPU synchronization stall inside the training hot-path —
        exactly the O(1) retrieval guarantee we need to hold.

        Calling resize_(0) first forces the storage to immediately surrender its CUDA
        allocation back to torch's caching allocator in-place, *before* the Python
        object is collected.  The new block's Adam buffers can then be allocated from
        already-freed memory, keeping VRAM pressure flat and avoiding GC-triggered
        cudaMalloc round-trips.
        """
        prev_block = self.blocks[self.active_block_idx]
        for p in prev_block:
            if p in self.state:
                state_dict = self.state[p]
                for key in ('exp_avg', 'exp_avg_sq'):
                    if key in state_dict:
                        buf = state_dict[key]
                        if buf.is_cuda:
                            # Immediately return the CUDA allocation to the caching
                            # allocator without waiting for Python GC to run.
                            buf.untyped_storage().resize_(0)
                del self.state[p]
        self.active_block_idx = idx

    @torch.no_grad()
    def step_param(self, p: nn.Parameter):
        """Applies the active (BAdam) or inactive (signSGD/SGD) update to a single
        parameter as soon as its gradient is ready. Caller is responsible for
        clearing p.grad afterward (e.g. from a post-accumulate-grad hook)."""
        if p.grad is None:
            return

        group = self.param_groups[0]
        beta1, beta2 = group['betas']
        is_active = self._param_to_block_idx[p] == self.active_block_idx

        if is_active:
            state = self.state[p]
            if len(state) == 0:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p, dtype=torch.float32)
                state['exp_avg_sq'] = torch.zeros_like(p, dtype=torch.float32)

            exp_avg, exp_avg_sq = state['exp_avg'], state['exp_avg_sq']
            state['step'] += 1
            grad = p.grad.float()

            exp_avg.mul_(beta1).add_(grad, alpha=1 - beta1)
            exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)

            bias_correction1 = 1 - beta1 ** state['step']
            bias_correction2 = 1 - beta2 ** state['step']
            step_size = group['lr'] / bias_correction1
            denom = (exp_avg_sq.sqrt() / (bias_correction2 ** 0.5)).add_(group['eps'])

            update = (-step_size * (exp_avg / denom)).to(dtype=p.dtype)
            p.add_(update)
        else:
            # Stateless landscape correction - no persistent buffers needed,
            # which is exactly what keeps inactive blocks cheap regardless of
            # how many of them exist.
            if group['update_type'] == "signSGD":
                p.add_(torch.sign(p.grad), alpha=-group['inactive_lr'])
            else:
                p.add_(p.grad, alpha=-group['inactive_lr'])

    def step(self, closure=None):
        raise NotImplementedError(
            "BlockCyclingOptimizer applies updates per-parameter as gradients become "
            "ready (see step_param / register_block_cycling_hooks), not via a single "
            "batched step() call."
        )


def register_block_cycling_hooks(blocks: List[List[nn.Parameter]], optimizer: BlockCyclingOptimizer):
    """
    Registers post-accumulate-grad hooks that call optimizer.step_param on each
    parameter immediately, then clear its gradient - mirroring
    register_layer_wise_optimizer_hooks below, but routed through a single
    shared BlockCyclingOptimizer instead of one optimizer per parameter.
    """
    hooks = []
    for block in blocks:
        for p in block:
            def create_hook(param):
                def hook_fn(leaf_param):
                    optimizer.step_param(leaf_param)
                    leaf_param.grad = None
                return hook_fn
            hooks.append(p.register_post_accumulate_grad_hook(create_hook(p)))
    return hooks


def register_layer_wise_optimizer_hooks(model: nn.Module, optimizers_dict: Dict[nn.Parameter, Optimizer]):
    """
    Registers post-accumulate grad hooks on all trainable parameters.
    As soon as gradients accumulate for a layer, the hook triggers the sub-optimizer,
    updates the weights, and sets param.grad = None to reclaim memory immediately.
    """
    hooks = []
    for p in model.parameters():
        if p.requires_grad:
            def create_hook(param):
                def hook_fn(leaf_param):
                    if leaf_param.grad is not None:
                        opt = optimizers_dict[leaf_param]
                        opt.step()
                        leaf_param.grad = None
                return hook_fn
            
            # Note: PyTorch's register_post_accumulate_grad_hook takes a hook that accepts
            # the parameter tensor itself.
            h = p.register_post_accumulate_grad_hook(create_hook(p))
            hooks.append(h)
    return hooks
