import torch
import torch.nn as nn

from neuro_symbolic import (
    BitLinear,
    LowRankAdapter,
    QWEN3_BITLINEAR_TARGETS,
    add_low_rank_adapters,
    collect_bitlinear_layer_blocks,
    collect_low_rank_adapter_parameters,
    freeze_non_adapter_parameters,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)


class TinyQwenAttention(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.q_norm = nn.LayerNorm(hidden_size)
        self.k_norm = nn.LayerNorm(hidden_size)

    def forward(self, x):
        q = self.q_norm(self.q_proj(x))
        k = self.k_norm(self.k_proj(x))
        v = self.v_proj(x)
        return self.o_proj(q + k + v)


class TinyQwenMLP(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.down_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.activation = nn.SiLU()

    def forward(self, x):
        return self.down_proj(self.activation(self.gate_proj(x)) * self.up_proj(x))


class TinyQwenDecoderLayer(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.input_layernorm = nn.LayerNorm(hidden_size)
        self.self_attn = TinyQwenAttention(hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(hidden_size)
        self.mlp = TinyQwenMLP(hidden_size)
        self.extra_projection = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x):
        attn = self.self_attn(self.input_layernorm(x))
        x = x + attn
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x + self.extra_projection(x)


class TinyQwenBackbone(nn.Module):
    def __init__(self, hidden_size: int, num_layers: int, vocab_size: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = nn.ModuleList([TinyQwenDecoderLayer(hidden_size) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_size)

    def forward(self, input_ids):
        x = self.embed_tokens(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class TinyQwenForCausalLM(nn.Module):
    def __init__(self, hidden_size: int = 8, num_layers: int = 2, vocab_size: int = 16):
        super().__init__()
        self.model = TinyQwenBackbone(hidden_size, num_layers, vocab_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight

    def forward(self, input_ids):
        return self.lm_head(self.model(input_ids))


def test_swap_linear_to_bitlinear_preserves_qwen_lambda_zero_equivalence():
    torch.manual_seed(0)
    model = TinyQwenForCausalLM()
    input_ids = torch.tensor([[1, 2, 3, 4]])
    with torch.no_grad():
        reference = model(input_ids)

    swapped = swap_linear_to_bitlinear(model, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 0.0)

    assert swapped == 2 * len(QWEN3_BITLINEAR_TARGETS)
    assert all(not module.apply_rmsnorm for module in model.modules() if isinstance(module, BitLinear))
    assert isinstance(model.model.layers[0].self_attn.q_proj, BitLinear)
    assert isinstance(model.model.layers[0].mlp.down_proj, BitLinear)
    assert isinstance(model.model.layers[0].extra_projection, nn.Linear)
    assert isinstance(model.model.embed_tokens, nn.Embedding)
    assert isinstance(model.lm_head, nn.Linear)
    assert model.lm_head.weight is model.model.embed_tokens.weight

    with torch.no_grad():
        after_swap = model(input_ids)
    assert torch.allclose(reference, after_swap, atol=1e-5)


def test_swap_linear_to_bitlinear_is_idempotent_and_keeps_dtype():
    model = TinyQwenForCausalLM().to(dtype=torch.float64)

    first = swap_linear_to_bitlinear(model, apply_rmsnorm=False)
    second = swap_linear_to_bitlinear(model, apply_rmsnorm=False)

    assert first == 2 * len(QWEN3_BITLINEAR_TARGETS)
    assert second == 0
    assert model.model.layers[0].self_attn.q_proj.weight.dtype == torch.float64


def test_collect_bitlinear_layer_blocks_returns_one_block_per_decoder_layer():
    model = TinyQwenForCausalLM(num_layers=3)
    swap_linear_to_bitlinear(model, apply_rmsnorm=False)

    blocks = collect_bitlinear_layer_blocks(model)

    assert len(blocks) == 3
    assert all(len(block) == len(QWEN3_BITLINEAR_TARGETS) for block in blocks)
    block_param_ids = {id(param) for block in blocks for param in block}
    bitlinear_weight_ids = {id(module.weight) for module in model.modules() if isinstance(module, BitLinear)}
    assert block_param_ids == bitlinear_weight_ids


def test_add_low_rank_adapters_wraps_bitlinear_targets_and_preserves_zero_delta_initially():
    torch.manual_seed(0)
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, target_modules={"q_proj", "o_proj"}, apply_rmsnorm=False)
    set_bitlinear_lambda(model, 1.0)
    input_ids = torch.tensor([[1, 2, 3]])
    with torch.no_grad():
        reference = model(input_ids)

    added = add_low_rank_adapters(model, target_modules={"q_proj", "o_proj"}, rank=2, alpha=4.0)

    assert added == 2
    assert isinstance(model.model.layers[0].self_attn.q_proj, LowRankAdapter)
    assert isinstance(model.model.layers[0].self_attn.q_proj.base, BitLinear)
    assert isinstance(model.model.layers[0].self_attn.o_proj, LowRankAdapter)
    with torch.no_grad():
        after = model(input_ids)
    assert torch.allclose(reference, after, atol=1e-6)


def test_freeze_non_adapter_parameters_leaves_only_low_rank_weights_trainable():
    model = TinyQwenForCausalLM(hidden_size=8, num_layers=1)
    swap_linear_to_bitlinear(model, target_modules={"q_proj"}, apply_rmsnorm=False)
    add_low_rank_adapters(model, target_modules={"q_proj"}, rank=2, alpha=4.0)

    trainable = freeze_non_adapter_parameters(model)
    adapter_params = collect_low_rank_adapter_parameters(model)

    assert trainable == len(adapter_params)
    assert adapter_params
    assert all(param.requires_grad for param in adapter_params)
    assert all(
        param.requires_grad == any(param is adapter_param for adapter_param in adapter_params)
        for param in model.parameters()
    )
