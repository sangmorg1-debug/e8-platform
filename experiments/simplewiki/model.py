"""
Same ternary BitNet architecture validated in experiments/tinystories/ -
every linear projection (attention q/k/v/o, FFN, and the output head) is a
ternary BitLinear layer. The capability expansion here is the training
data/vocabulary (Simple English Wikipedia, 16,384-token vocab), not the
architecture - kept identical to the validated TinyStories config so any
quality difference is attributable to the data, not confounded by an
architecture change.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_symbolic import BitLinear, BitEmbedding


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


class BitWikiLM(nn.Module):
    def __init__(self, vocab_size: int, max_seq_len: int = 256, d_model: int = 768,
                 n_heads: int = 12, n_layers: int = 8, d_hidden: int = 3072,
                 use_checkpoint: bool = True, scaling_mode: str = "median",
                 use_qat_embedding: bool = False):
        super().__init__()
        self.max_seq_len = max_seq_len
        if use_qat_embedding:
            self.token_emb = BitEmbedding(vocab_size, d_model, scaling_mode="dynamic")
        else:
            self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, d_hidden, use_checkpoint, scaling_mode)
            for _ in range(n_layers)
        ])
        self.norm_f = nn.LayerNorm(d_model)
        self.lm_head = BitLinear(d_model, vocab_size, bias=False,
                                  use_checkpoint=use_checkpoint, scaling_mode=scaling_mode)
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def set_lambda(self, value: float):
        for m in self.modules():
            if isinstance(m, (BitLinear, BitEmbedding)):
                m.set_lambda(value)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor = None):
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)

        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1, :].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1))

        return logits, loss

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
