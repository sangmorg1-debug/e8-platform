from __future__ import annotations

from collections.abc import Iterable

import torch
import torch.nn as nn

from .quantization import BitLinear


QWEN3_BITLINEAR_TARGETS = frozenset(
    {
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    }
)


def swap_linear_to_bitlinear(
    model: nn.Module,
    target_modules: Iterable[str] = QWEN3_BITLINEAR_TARGETS,
    *,
    apply_rmsnorm: bool = False,
    use_checkpoint: bool = False,
    scaling_mode: str = "mean",
) -> int:
    """Replace selected HuggingFace-style ``nn.Linear`` children with ``BitLinear``.

    The default target set is the Qwen3/Llama-family attention and MLP
    projections. Embeddings, ``lm_head``, normalization modules, and Qwen3 q/k
    norm modules are not in the default target set and remain full precision.

    Keep ``apply_rmsnorm=False`` for pretrained pre-norm models such as Qwen3.
    That preserves lambda_t=0 equivalence with the original ``nn.Linear``
    modules instead of inserting an extra RMSNorm.
    """
    targets = set(target_modules)
    swapped = 0

    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if child_name not in targets or not isinstance(child, nn.Linear):
                continue

            bit_layer = BitLinear(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                use_checkpoint=use_checkpoint,
                apply_rmsnorm=apply_rmsnorm,
                scaling_mode=scaling_mode,
            ).to(device=child.weight.device, dtype=child.weight.dtype)

            with torch.no_grad():
                bit_layer.weight.copy_(child.weight)
                if child.bias is not None:
                    bit_layer.bias.copy_(child.bias)

            setattr(parent, child_name, bit_layer)
            swapped += 1

    return swapped


def set_bitlinear_lambda(model: nn.Module, value: float) -> None:
    """Set ``lambda_t`` on every ``BitLinear`` module in a model."""
    for module in model.modules():
        if isinstance(module, BitLinear):
            module.set_lambda(value)


def collect_bitlinear_layer_blocks(model: nn.Module) -> list[list[nn.Parameter]]:
    """Return one BitLinear parameter block per decoder layer.

    The returned block list is shaped for ``BlockCyclingOptimizer``: each block
    contains the BitLinear parameters belonging to one decoder layer. Empty
    layers are skipped.
    """
    blocks: list[list[nn.Parameter]] = []
    for layer in _find_decoder_layers(model):
        block: list[nn.Parameter] = []
        for module in layer.modules():
            if isinstance(module, BitLinear):
                block.append(module.weight)
                if module.bias is not None:
                    block.append(module.bias)
        if block:
            blocks.append(block)
    return blocks


def _find_decoder_layers(model: nn.Module):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "layers"):
        return model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Could not find decoder layers at model.model.layers, model.layers, or model.transformer.h.")
