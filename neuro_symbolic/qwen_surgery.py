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


class LowRankAdapter(nn.Module):
    """Low-rank residual adapter for Linear-like projection modules.

    The wrapped base module stays in the forward path. The adapter starts as a
    zero delta because ``lora_b`` is zero-initialized, matching LoRA's safe
    initialization behavior without adding a PEFT dependency.
    """

    def __init__(self, base: nn.Module, *, rank: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        if rank < 1:
            raise ValueError("rank must be >= 1.")
        if not hasattr(base, "in_features") or not hasattr(base, "out_features"):
            raise ValueError("LowRankAdapter base module must expose in_features and out_features.")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        in_features = int(getattr(base, "in_features"))
        out_features = int(getattr(base, "out_features"))
        dtype = next(base.parameters()).dtype
        device = next(base.parameters()).device
        self.lora_a = nn.Linear(in_features, self.rank, bias=False).to(device=device, dtype=dtype)
        self.lora_b = nn.Linear(self.rank, out_features, bias=False).to(device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.lora_b(self.lora_a(x)) * self.scaling)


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


def add_low_rank_adapters(
    model: nn.Module,
    target_modules: Iterable[str] = QWEN3_BITLINEAR_TARGETS,
    *,
    rank: int = 4,
    alpha: float = 8.0,
) -> int:
    """Wrap selected Linear-like children with trainable low-rank adapters."""

    targets = set(target_modules)
    wrapped = 0
    for parent in model.modules():
        for child_name, child in list(parent.named_children()):
            if child_name not in targets or isinstance(child, LowRankAdapter):
                continue
            if not isinstance(child, (nn.Linear, BitLinear)):
                continue
            setattr(parent, child_name, LowRankAdapter(child, rank=rank, alpha=alpha))
            wrapped += 1
    return wrapped


def collect_low_rank_adapter_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, LowRankAdapter):
            params.extend(module.lora_a.parameters())
            params.extend(module.lora_b.parameters())
    return params


def freeze_non_adapter_parameters(model: nn.Module) -> int:
    adapter_param_ids = {id(param) for param in collect_low_rank_adapter_parameters(model)}
    trainable = 0
    for param in model.parameters():
        is_adapter = id(param) in adapter_param_ids
        param.requires_grad = is_adapter
        if is_adapter:
            trainable += 1
    return trainable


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
