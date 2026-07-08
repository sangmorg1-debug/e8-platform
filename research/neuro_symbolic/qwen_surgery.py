from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import FusedPacked2BitLinear, FusedPackedTernaryLinear
from .quantization import BitLinear, pack_2bit, pack_ternary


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

    def __init__(self, base: nn.Module, *, rank: int = 4, alpha: float = 8.0, use_dora: bool = False, use_hgf: bool = False) -> None:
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

        self.use_dora = use_dora
        if use_dora:
            with torch.no_grad():
                W0 = self._get_base_weight()
                norm_val = torch.norm(W0, p=2, dim=1, keepdim=True)
                self.dora_m = nn.Parameter(norm_val.to(device=device, dtype=dtype))
        else:
            self.register_parameter("dora_m", None)

        self.use_hgf = use_hgf
        if use_hgf:
            # Initialize with a large negative value so that sigmoid(gate) is near zero at step zero
            self.hgf_gate = nn.Parameter(torch.tensor(-5.0, device=device, dtype=dtype))
        else:
            self.register_parameter("hgf_gate", None)

    def _get_base_weight(self) -> torch.Tensor:
        if hasattr(self.base, "quantize_weights"):
            w_quant, gamma = self.base.quantize_weights()
            return w_quant * gamma
        else:
            return self.base.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate_scale = torch.sigmoid(self.hgf_gate) if self.use_hgf else 1.0
        
        if not self.use_dora:
            base_out = self.base(x)
            adapter_in = x.to(dtype=self.lora_a.weight.dtype)
            adapter_delta = self.lora_b(self.lora_a(adapter_in)) * (self.scaling * gate_scale)
            return base_out + adapter_delta.to(dtype=base_out.dtype)
        
        W0 = self._get_base_weight()
        delta_W = (self.lora_b.weight @ self.lora_a.weight) * (self.scaling * gate_scale)
        W_eff = W0 + delta_W
        W_norm = W_eff / (torch.norm(W_eff, p=2, dim=1, keepdim=True) + 1e-8)
        W_dora = self.dora_m * W_norm
        
        if hasattr(self.base, "rms_norm") and getattr(self.base, "apply_rmsnorm", False):
            x_norm = self.base.rms_norm(x)
        else:
            x_norm = x
            
        return F.linear(x_norm, W_dora, self.base.bias)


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
    use_dsq: bool = False,
    dsq_alpha: float = 0.5,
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
                use_dsq=use_dsq and (child_name == "down_proj"),
                dsq_alpha=dsq_alpha,
            ).to(device=child.weight.device, dtype=child.weight.dtype)

            with torch.no_grad():
                bit_layer.weight.copy_(child.weight)
                if child.bias is not None:
                    bit_layer.bias.copy_(child.bias)

            setattr(parent, child_name, bit_layer)
            swapped += 1

    return swapped


def pack_bitlinear_modules(
    model: nn.Module,
    target_modules: Iterable[str] = QWEN3_BITLINEAR_TARGETS,
    *,
    bits: int = 2,
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
) -> int:
    """Replace selected ``BitLinear`` children with packed inference layers.

    The packed layer is initialized from the BitLinear layer's lambda-1
    quantized weights, so its forward path should match ``BitLinear`` at
    ``lambda_t=1``. This is the bridge used for adapter-on-packed experiments:
    the compressed base becomes the real packed inference module, while LoRA
    adapters remain the only trainable parameters.
    """
    if bits not in {1, 2}:
        raise ValueError("bits must be 1 for ternary packing or 2 for 2-bit packing.")

    targets = set(target_modules)
    packed = 0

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
            if child_name not in targets or not isinstance(child, BitLinear):
                continue

            if bits == 2:
                packed_layer = FusedPacked2BitLinear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    apply_rmsnorm=False,
                )
                pack_fn = pack_2bit
            else:
                packed_layer = FusedPackedTernaryLinear(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    apply_rmsnorm=False,
                )
                pack_fn = pack_ternary

            packed_layer = packed_layer.to(device=child.weight.device)
            w_quant, gamma = child.quantize_weights()
            packed_layer.load_packed_weights(pack_fn(w_quant), float(gamma.detach().cpu()))
            if child.bias is not None:
                with torch.no_grad():
                    packed_layer.bias.copy_(child.bias)

            setattr(parent, child_name, packed_layer)
            packed += 1

    return packed


def add_low_rank_adapters(
    model: nn.Module,
    target_modules: Iterable[str] = QWEN3_BITLINEAR_TARGETS,
    *,
    rank: int = 4,
    alpha: float = 8.0,
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
    use_dora: bool = False,
    use_hgf: bool = False,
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

            setattr(parent, child_name, LowRankAdapter(child, rank=rank, alpha=alpha, use_dora=use_dora, use_hgf=use_hgf))
            wrapped += 1
    return wrapped


def collect_low_rank_adapter_parameters(model: nn.Module) -> list[nn.Parameter]:
    params: list[nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, LowRankAdapter):
            params.extend(module.lora_a.parameters())
            params.extend(module.lora_b.parameters())
            if hasattr(module, "dora_m") and module.dora_m is not None:
                params.append(module.dora_m)
            if hasattr(module, "hgf_gate") and module.hgf_gate is not None:
                params.append(module.hgf_gate)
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
            entry = {
                "name": name,
                "rank": module.rank,
                "alpha": module.alpha,
                "lora_a": module.lora_a.weight.detach().cpu().clone(),
                "lora_b": module.lora_b.weight.detach().cpu().clone(),
                "use_dora": module.use_dora,
                "use_hgf": module.use_hgf,
            }
            if module.use_dora:
                entry["dora_m"] = module.dora_m.detach().cpu().clone()
            if module.use_hgf:
                entry["hgf_gate"] = module.hgf_gate.detach().cpu().clone()
            adapters.append(entry)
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
        
        saved_use_dora = bool(entry.get("use_dora", False))
        if saved_use_dora != bool(module.use_dora):
            raise ValueError(
                f"Adapter {model_name!r}: DoRA configuration mismatch: "
                f"saved {saved_use_dora}, model {bool(module.use_dora)}."
            )
        if saved_use_dora:
            saved_dora_m = entry.get("dora_m")
            if not torch.is_tensor(saved_dora_m):
                raise ValueError(f"Adapter {model_name!r}: saved dora_m is not a tensor.")
            if module.dora_m is None:
                raise ValueError(f"Adapter {model_name!r}: model is missing dora_m.")
            if tuple(saved_dora_m.shape) != tuple(module.dora_m.shape):
                raise ValueError(
                    f"Adapter {model_name!r}: dora_m shape mismatch: "
                    f"saved {tuple(saved_dora_m.shape)}, model {tuple(module.dora_m.shape)}."
                )

        saved_use_hgf = bool(entry.get("use_hgf", False))
        if saved_use_hgf != bool(module.use_hgf):
            raise ValueError(
                f"Adapter {model_name!r}: HGF configuration mismatch: "
                f"saved {saved_use_hgf}, model {bool(module.use_hgf)}."
            )
        if saved_use_hgf:
            saved_hgf_gate = entry.get("hgf_gate")
            if not torch.is_tensor(saved_hgf_gate):
                raise ValueError(f"Adapter {model_name!r}: saved hgf_gate is not a tensor.")
            if module.hgf_gate is None:
                raise ValueError(f"Adapter {model_name!r}: model is missing hgf_gate.")
            if tuple(saved_hgf_gate.shape) != tuple(module.hgf_gate.shape):
                raise ValueError(
                    f"Adapter {model_name!r}: hgf_gate shape mismatch: "
                    f"saved {tuple(saved_hgf_gate.shape)}, model {tuple(module.hgf_gate.shape)}."
                )

    with torch.no_grad():
        for (model_name, module), entry in zip(model_adapters, saved):
            module.lora_a.weight.copy_(
                entry["lora_a"].to(device=module.lora_a.weight.device, dtype=module.lora_a.weight.dtype)
            )
            module.lora_b.weight.copy_(
                entry["lora_b"].to(device=module.lora_b.weight.device, dtype=module.lora_b.weight.dtype)
            )
            if entry.get("use_dora", False):
                module.dora_m.copy_(
                    entry["dora_m"].to(device=module.dora_m.device, dtype=module.dora_m.dtype)
                )
            if entry.get("use_hgf", False):
                module.hgf_gate.copy_(
                    entry["hgf_gate"].to(device=module.hgf_gate.device, dtype=module.hgf_gate.dtype)
                )
    return {"adapter_count": len(model_adapters), "path": str(path)}


class DACCorrectedRMSNorm(nn.Module):
    """Wraps an RMSNorm layer to apply a deviation-aware bias correction vector."""
    def __init__(self, original_norm: nn.Module, *, correction_scale: float = 1.0) -> None:
        super().__init__()
        self.original_norm = original_norm
        self.correction_scale = float(correction_scale)
        self.bias_correction = nn.Parameter(
            torch.zeros(original_norm.weight.shape[0], device=original_norm.weight.device, dtype=original_norm.weight.dtype),
            requires_grad=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.original_norm(x - (self.bias_correction * self.correction_scale))


def apply_dac_corrections(model: nn.Module, report_path: Union[str, Path], *, correction_scale: float = 1.0) -> int:
    """Applies systematic mean-shift bias corrections to post_attention_layernorms."""
    import json
    with open(report_path, "r", encoding="utf-8") as f:
        report = json.load(f)
    
    if report.get("format") != "dac_activation_shift_v1":
        raise ValueError("Invalid shift report format.")

    # Find the decoder layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        layers = model.model.layers
    elif hasattr(model, "layers"):
        layers = model.layers
    else:
        raise ValueError("Could not find decoder layers.")

    layer_shifts = report.get("layers")
    if not isinstance(layer_shifts, dict):
        raise ValueError("DAC shift report must contain a 'layers' object.")

    validated: list[tuple[int, torch.Tensor]] = []
    for idx_str, shift_list in layer_shifts.items():
        idx = int(idx_str)
        if idx < 0 or idx >= len(layers):
            continue

        layer = layers[idx]
        if not hasattr(layer, "post_attention_layernorm"):
            raise ValueError(f"Layer {idx} does not expose post_attention_layernorm.")
        norm = layer.post_attention_layernorm
        reference_norm = norm.original_norm if isinstance(norm, DACCorrectedRMSNorm) else norm
        if not hasattr(reference_norm, "weight"):
            raise ValueError(f"Layer {idx} post_attention_layernorm has no weight tensor.")

        shift_tensor = torch.as_tensor(shift_list)
        expected_shape = tuple(reference_norm.weight.shape)
        if tuple(shift_tensor.shape) != expected_shape:
            raise ValueError(
                f"Layer {idx} DAC shift shape mismatch: "
                f"saved {tuple(shift_tensor.shape)}, model {expected_shape}."
            )
        validated.append((idx, shift_tensor))

    applied = 0
    for idx, shift_tensor in validated:
        layer = layers[idx]
        original_norm = layer.post_attention_layernorm
        
        if not isinstance(original_norm, DACCorrectedRMSNorm):
            wrapped_norm = DACCorrectedRMSNorm(original_norm, correction_scale=correction_scale)
            layer.post_attention_layernorm = wrapped_norm
        else:
            wrapped_norm = original_norm
            wrapped_norm.correction_scale = float(correction_scale)
            
        shift_tensor = shift_tensor.to(device=wrapped_norm.bias_correction.device, dtype=wrapped_norm.bias_correction.dtype)
        with torch.no_grad():
            wrapped_norm.bias_correction.copy_(shift_tensor)
        applied += 1
        
    return applied
