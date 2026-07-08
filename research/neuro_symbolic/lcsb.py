"""
LCSB (Layer-Cyclic Selective Backpropagation) implementation for Project N.
Provides the LCSBBlockWrapper which selectively detaches the layer's output from the 
gradient graph, allowing gradient to flow only through the residual identity connections 
for inactive blocks.
"""
from __future__ import annotations
import torch
import torch.nn as nn

class LCSBBlockWrapper(nn.Module):
    """
    A wrapper around a transformer decoder layer that can selectively disable
    backpropagation through the block's internal parameters using residual-detachment.
    
    When training and not active, it returns:
        y = x + (layer(x) - x).detach()
    which preserves the forward pass activation output but detaches the graph path
    through the layer, forcing the gradient to pass back solely through the identity x.
    """
    def __init__(self, layer: nn.Module) -> None:
        super().__init__()
        self.layer = layer
        self.is_active = True

    def forward(self, *args, **kwargs) -> tuple | torch.Tensor:
        if not self.training or self.is_active:
            return self.layer(*args, **kwargs)

        # Extract input hidden states (always the first positional argument or keyword)
        if len(args) > 0:
            x = args[0]
        else:
            x = kwargs.get("hidden_states")

        if x is None or not isinstance(x, torch.Tensor):
            # Fallback if we cannot isolate hidden_states
            return self.layer(*args, **kwargs)

        # Run normal block forward pass
        out = self.layer(*args, **kwargs)

        # Qwen2DecoderLayer/LlamaDecoderLayer returns a tuple where the first element is hidden_states
        if isinstance(out, tuple):
            out_hidden = out[0]
            # y = x + (out_hidden - x).detach()
            y = x + (out_hidden - x).detach()
            return (y,) + out[1:]
        else:
            return x + (out - x).detach()

    def __getattr__(self, name: str):
        # Delegate attributes to the underlying layer (e.g. attention, mlp, etc.)
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.layer, name)


def apply_lcsb_wrappers(model: nn.Module) -> list[LCSBBlockWrapper]:
    """
    Finds model.model.layers (standard HF Llama/Qwen format) and wraps each
    decoder block module in-place with an LCSBBlockWrapper. Returns the list of wrappers.
    """
    # Look for model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        # GPT-2 style fallback
        layers = model.transformer.h
    elif hasattr(model, "layers"):
        layers = model.layers
    else:
        raise ValueError("Could not find standard transformer layers module list (layers, h, or model.layers).")

    wrappers = []
    for i in range(len(layers)):
        wrapper = LCSBBlockWrapper(layers[i])
        layers[i] = wrapper
        wrappers.append(wrapper)
    return wrappers


def set_active_lcsb_block(wrappers: list[LCSBBlockWrapper], active_idx: int) -> None:
    """
    Sets is_active=True for wrappers[active_idx] and is_active=False for all others.
    """
    for idx, wrapper in enumerate(wrappers):
        wrapper.is_active = (idx == active_idx)
