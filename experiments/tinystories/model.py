"""
A small decoder-only transformer, trained from scratch, with every linear
projection (attention q/k/v/o, FFN, and the final lm_head) as a ternary
BitLinear layer. This is the actual original point of the neuro_symbolic
project: prove a BitNet-style model can be trained from scratch within a
constrained VRAM budget, not retrofit quantization onto an existing
pretrained model (see ROADMAP.md Phases 1-4, which were a different,
already-completed problem).

Sized up from the proven TinyStories fp16 reference configs (~384-512 dim,
6 layers) per the BitNet b1.58 Reloaded finding that ternary networks need
roughly double the hidden size to match fp16 effective capacity at small
scale.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_symbolic import BitLinear


def compute_repetition_labels(input_ids: torch.Tensor, lookback: int = 20) -> torch.Tensor:
    """
    label[b, t] = 1.0 if input_ids[b, t] appears anywhere in
    input_ids[b, max(0, t-lookback):t], else 0.0 - free supervision for the
    repetition-detection auxiliary head, derived purely from the input
    sequence. Vectorized: compares every position against every other
    position within the lookback window via a shifted-equality trick.
    """
    B, T = input_ids.shape
    labels = torch.zeros(B, T, device=input_ids.device, dtype=torch.float32)
    for shift in range(1, lookback + 1):
        if shift >= T:
            break
        shifted = torch.full((B, T), -1, device=input_ids.device, dtype=input_ids.dtype)
        shifted[:, shift:] = input_ids[:, :-shift]
        labels = torch.maximum(labels, (input_ids == shifted).float())
    return labels


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_checkpoint: bool, scaling_mode: str):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        def bl(in_f, out_f):
            return BitLinear(in_f, out_f, bias=False, use_checkpoint=use_checkpoint, scaling_mode=scaling_mode)

        self.q_proj = bl(d_model, d_model)
        self.k_proj = bl(d_model, d_model)
        self.v_proj = bl(d_model, d_model)
        self.o_proj = bl(d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class FFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, use_checkpoint: bool, scaling_mode: str):
        super().__init__()
        self.fc1 = BitLinear(d_model, d_hidden, bias=False, use_checkpoint=use_checkpoint, scaling_mode=scaling_mode)
        self.fc2 = BitLinear(d_hidden, d_model, bias=False, use_checkpoint=use_checkpoint, scaling_mode=scaling_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, use_checkpoint: bool, scaling_mode: str):
        super().__init__()
        self.attn = CausalSelfAttention(d_model, n_heads, use_checkpoint, scaling_mode)
        self.ffn = FFN(d_model, d_hidden, use_checkpoint, scaling_mode)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x)
        x = x + self.ffn(x)
        return x


class BitTinyStoriesLM(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int = 256, d_model: int = 768,
                 n_heads: int = 12, n_layers: int = 8, d_hidden: int = 3072,
                 use_checkpoint: bool = True, scaling_mode: str = "median"):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_hidden, use_checkpoint, scaling_mode)
            for _ in range(n_layers)
        ])
        self.norm_f = nn.LayerNorm(d_model)
        # The final projection is also ternary BitLinear - the actual point
        # of this model is proving the whole stack (including the output
        # head) can be trained ternary from scratch, not just the body.
        self.lm_head = BitLinear(d_model, vocab_size, bias=False,
                                  use_checkpoint=use_checkpoint, scaling_mode=scaling_mode)

        # Auxiliary "reasoning head": a small classifier sharing the backbone's
        # existing 768-dim hidden states (no architecture change to the body),
        # trained jointly with the main LM loss to predict whether each token
        # is a repeat of something seen recently. Labels are free - derived
        # directly from the input sequence, no annotation needed. Targets the
        # specific failure mode found by direct evaluation ("the robot and
        # the robot", "Grandma and Grandma"): the model isn't running out of
        # context, it's failing to track entity/word recency within context
        # it already has. This auxiliary signal is discarded at generation
        # time - its value is purely in shaping the shared backbone's
        # representations during training.
        self.repetition_head = nn.Linear(d_model, 1)

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_lambda(self, value: float):
        for m in self.modules():
            if isinstance(m, BitLinear):
                m.set_lambda(value)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None,
                aux_loss_weight: float = 0.0, repetition_lookback: int = 20):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)),
                                    labels[:, 1:].reshape(-1))

            if aux_loss_weight > 0.0:
                rep_labels = compute_repetition_labels(input_ids, repetition_lookback)
                rep_logits = self.repetition_head(x).squeeze(-1)
                aux_loss = F.binary_cross_entropy_with_logits(rep_logits, rep_labels)
                loss = loss + aux_loss_weight * aux_loss

        return logits, loss

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
