from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Union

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

        # Determine device and dtype safely from parameters or buffers
        params = list(base.parameters())
        if params:
            dtype = params[0].dtype
            device = params[0].device
        else:
            # Find first buffer that has a valid floating point or complex dtype
            floating_buffers = [buf for buf in base.buffers() if buf.dtype.is_floating_point or buf.dtype.is_complex]
            if floating_buffers:
                dtype = floating_buffers[0].dtype
                device = floating_buffers[0].device
            else:
                all_buffers = list(base.buffers())
                device = all_buffers[0].device if all_buffers else torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
                dtype = torch.bfloat16

        self.lora_a = nn.Linear(in_features, self.rank, bias=False).to(device=device, dtype=dtype)
        self.lora_b = nn.Linear(self.rank, out_features, bias=False).to(device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.lora_a.weight, a=5**0.5)
        nn.init.zeros_(self.lora_b.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + (self.lora_b(self.lora_a(x)) * self.scaling)


def get_target_decoder_layers(
    model: nn.Module,
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
) -> list[nn.Module] | None:
    """Collect decoder layers, skipping excluded boundaries when a stack exists."""
    if exclude_start_layers < 0:
        raise ValueError("exclude_start_layers must be >= 0.")
    if exclude_end_layers < 0:
        raise ValueError("exclude_end_layers must be >= 0.")

    try:
        layers = list(_find_decoder_layers(model))
    except ValueError:
        return None

    end_idx = len(layers) - exclude_end_layers
    if end_idx <= exclude_start_layers:
        return []
    return layers[exclude_start_layers:end_idx]


def swap_linear_to_bitlinear(
    model: nn.Module,
    target_modules: Iterable[str] = QWEN3_BITLINEAR_TARGETS,
    *,
    apply_rmsnorm: bool = False,
    use_checkpoint: bool = False,
    scaling_mode: str = "mean",
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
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

    target_layers = get_target_decoder_layers(model, exclude_start_layers, exclude_end_layers)
    if target_layers is None:
        target_submodules = set(model.modules())
    else:
        target_submodules = set()
        for layer in target_layers:
            target_submodules.update(layer.modules())

    for parent in model.modules():
        if parent not in target_submodules:
            continue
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
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
) -> int:
    """Wrap selected Linear-like children with trainable low-rank adapters."""
    targets = set(target_modules)
    wrapped = 0

    target_layers = get_target_decoder_layers(model, exclude_start_layers, exclude_end_layers)
    if target_layers is None:
        target_submodules = set(model.modules())
    else:
        target_submodules = set()
        for layer in target_layers:
            target_submodules.update(layer.modules())

    for parent in model.modules():
        if parent not in target_submodules:
            continue
        for child_name, child in list(parent.named_children()):
            if child_name not in targets or isinstance(child, LowRankAdapter):
                continue
            if not (hasattr(child, "in_features") and hasattr(child, "out_features")):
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


_ADAPTER_STATE_FORMAT = "lora_adapter_state_v1"


def save_adapter_state(
    model: nn.Module,
    path: Union[str, Path],
) -> dict[str, object]:
    """Persist all ``LowRankAdapter`` weights in *model* to *path*.

    The saved file can be reloaded with :func:`load_adapter_state`.  Adapters
    are keyed by their fully-qualified module name so load can detect structural
    mismatches before touching any weights.

    Returns a summary dict with ``adapter_count`` and ``path``.
    """
    adapters: list[dict[str, object]] = []
    for name, module in model.named_modules():
        if isinstance(module, LowRankAdapter):
            adapters.append(
                {
                    "name": name,
                    "rank": module.rank,
                    "alpha": module.alpha,
                    "lora_a": module.lora_a.weight.detach().cpu().clone(),
                    "lora_b": module.lora_b.weight.detach().cpu().clone(),
                }
            )
    state = {
        "format": _ADAPTER_STATE_FORMAT,
        "adapter_count": len(adapters),
        "adapters": adapters,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
    return {"adapter_count": len(adapters), "path": str(path)}


def load_adapter_state(
    model: nn.Module,
    path: Union[str, Path],
) -> dict[str, object]:
    """Reload adapter weights saved by :func:`save_adapter_state` into *model*.

    Validates format tag, adapter count, and per-adapter rank before copying
    any weights.  Weights are cast to the device and dtype of the target module.

    Returns a summary dict with ``adapter_count`` and ``path``.

    Raises ``ValueError`` if the file format, adapter count, or any adapter
    rank does not match the model.
    """
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if state.get("format") != _ADAPTER_STATE_FORMAT:
        raise ValueError(
            f"Unrecognized adapter state format: {state.get('format')!r}. "
            f"Expected {_ADAPTER_STATE_FORMAT!r}."
        )
    saved: list[dict[str, object]] = state["adapters"]
    model_adapters = [(name, mod) for name, mod in model.named_modules() if isinstance(mod, LowRankAdapter)]
    if len(saved) != len(model_adapters):
        raise ValueError(
            f"Adapter count mismatch: saved {len(saved)}, model has {len(model_adapters)}."
        )

    for (model_name, module), entry in zip(model_adapters, saved):
        saved_name = entry.get("name")
        if saved_name != model_name:
            raise ValueError(
                f"Adapter name mismatch: saved {saved_name!r}, model has {model_name!r}."
            )
        if int(entry["rank"]) != module.rank:
            raise ValueError(
                f"Adapter {model_name!r}: saved rank {entry['rank']} != model rank {module.rank}."
            )
        for key, target_weight in (
            ("lora_a", module.lora_a.weight),
            ("lora_b", module.lora_b.weight),
        ):
            saved_weight = entry.get(key)
            if not torch.is_tensor(saved_weight):
                raise ValueError(f"Adapter {model_name!r}: saved {key} is not a tensor.")
            if tuple(saved_weight.shape) != tuple(target_weight.shape):
                raise ValueError(
                    f"Adapter {model_name!r}: {key} shape mismatch: "
                    f"saved {tuple(saved_weight.shape)}, model {tuple(target_weight.shape)}."
                )

    with torch.no_grad():
        for (model_name, module), entry in zip(model_adapters, saved):
            module.lora_a.weight.copy_(
                entry["lora_a"].to(device=module.lora_a.weight.device, dtype=module.lora_a.weight.dtype)
            )
            module.lora_b.weight.copy_(
                entry["lora_b"].to(device=module.lora_b.weight.device, dtype=module.lora_b.weight.dtype)
            )
    return {"adapter_count": len(model_adapters), "path": str(path)}
