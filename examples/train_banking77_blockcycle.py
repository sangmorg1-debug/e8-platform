"""
Re-validates the BANKING77 real-data run using the actual fixes from the
scaling investigation, instead of the original per-parameter BREADOptimizer:

  - BlockCyclingOptimizer with a real rotation schedule: only one block (a
    transformer layer, or the head) is "active" (full BAdam/Adam) at a time;
    every other block gets a cheap, stateless signSGD update. The active
    block rotates periodically during training.
  - BitLinear layers use_checkpoint=True, recomputing the RMSNorm/ternary
    quantization intermediates during backward instead of retaining them.

The original train_banking77.py run hit 77.08% test accuracy, but it used
one permanently-active BREADOptimizer per parameter - which is memory-wise
equivalent to plain Adam, not real block-coordinate descent. This script
is the actual test of whether the memory-bounded scheme still trains well
when most parameters most of the time only get the cheap update.
"""
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoTokenizer

from neuro_symbolic import (
    BitLinear,
    BlockCyclingOptimizer,
    register_block_cycling_hooks,
    FusedLinearCrossEntropy,
)

ROTATE_EVERY_N_BATCHES = 20


class BitAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, use_checkpoint: bool):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.q_proj = BitLinear(d_model, d_model, use_checkpoint=use_checkpoint)
        self.k_proj = BitLinear(d_model, d_model, use_checkpoint=use_checkpoint)
        self.v_proj = BitLinear(d_model, d_model, use_checkpoint=use_checkpoint)
        self.o_proj = BitLinear(d_model, d_model, use_checkpoint=use_checkpoint)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

        scores = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        key_mask = attn_mask[:, None, None, :] == 0
        scores = scores.masked_fill(key_mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        out = (attn @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.o_proj(out)


class BitFFN(nn.Module):
    def __init__(self, d_model: int, d_hidden: int, use_checkpoint: bool):
        super().__init__()
        self.fc1 = BitLinear(d_model, d_hidden, use_checkpoint=use_checkpoint)
        self.fc2 = BitLinear(d_hidden, d_model, use_checkpoint=use_checkpoint)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class BitTransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_hidden: int, use_checkpoint: bool):
        super().__init__()
        self.attn = BitAttention(d_model, n_heads, use_checkpoint)
        self.ffn = BitFFN(d_model, d_hidden, use_checkpoint)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(x, attn_mask)
        x = x + self.ffn(x)
        return x


class BitClassifier(nn.Module):
    def __init__(self, vocab_size: int, num_classes: int, max_seq_len: int,
                 d_model: int = 128, n_heads: int = 4, n_layers: int = 2, d_hidden: int = 256,
                 use_checkpoint: bool = True):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)
        self.blocks = nn.ModuleList(
            [BitTransformerBlock(d_model, n_heads, d_hidden, use_checkpoint) for _ in range(n_layers)]
        )
        self.head = FusedLinearCrossEntropy(d_model, num_classes, bias=False)

    def encode(self, input_ids: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        B, T = input_ids.shape
        positions = torch.arange(T, device=input_ids.device).unsqueeze(0)
        x = self.token_emb(input_ids) + self.pos_emb(positions)
        for block in self.blocks:
            x = block(x, attn_mask)
        mask = attn_mask.unsqueeze(-1).float()
        return (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)

    def forward(self, input_ids: torch.Tensor, attn_mask: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        pooled = self.encode(input_ids, attn_mask)
        return self.head(pooled, labels)


def make_block_cycling_optimizer(model: BitClassifier):
    """One block per transformer layer, plus one for the head - this is the
    actual granularity that 'active block' rotation operates at."""
    blocks = [list(block.parameters()) for block in model.blocks] + [list(model.head.parameters())]
    optimizer = BlockCyclingOptimizer(blocks, lr=1e-3, inactive_lr=1e-5, update_type="signSGD")
    optimizer.set_active_block(0)
    hooks = register_block_cycling_hooks(blocks, optimizer)
    return optimizer, hooks, len(blocks)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Scheme: BlockCyclingOptimizer (real eviction + rotation every {ROTATE_EVERY_N_BATCHES} batches) "
          f"+ checkpointed BitLinear\n")

    print("Loading BANKING77...")
    ds = load_dataset("mteb/banking77")
    num_classes = max(ds["train"]["label"]) + 1
    print(f"Train: {len(ds['train'])}  Test: {len(ds['test'])}  Classes: {num_classes}")

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    max_seq_len = 24

    def tokenize(texts):
        enc = tokenizer(texts, padding="max_length", truncation=True, max_length=max_seq_len, return_tensors="pt")
        return enc["input_ids"], enc["attention_mask"]

    print("Tokenizing...")
    train_ids, train_mask = tokenize(list(ds["train"]["text"]))
    test_ids, test_mask = tokenize(list(ds["test"]["text"]))
    train_labels = torch.tensor(list(ds["train"]["label"]), dtype=torch.long)
    test_labels = torch.tensor(list(ds["test"]["label"]), dtype=torch.long)

    model = BitClassifier(vocab_size=tokenizer.vocab_size, num_classes=num_classes, max_seq_len=max_seq_len).to(device)

    embed_params = list(model.token_emb.parameters()) + list(model.pos_emb.parameters())
    embed_optimizer = torch.optim.AdamW(embed_params, lr=1e-3)
    block_optimizer, hooks, n_blocks = make_block_cycling_optimizer(model)
    print(f"Blocks under rotation: {n_blocks} (2 transformer layers + head)")

    batch_size = 64
    epochs = 3
    n_train = train_ids.size(0)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    print("\nTraining...")
    train_start = time.perf_counter()
    avg_loss = None
    global_step = 0
    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train)
        total_loss, n_batches = 0.0, 0
        for start in range(0, n_train, batch_size):
            if global_step % ROTATE_EVERY_N_BATCHES == 0:
                block_optimizer.set_active_block((global_step // ROTATE_EVERY_N_BATCHES) % n_blocks)

            idx = perm[start:start + batch_size]
            ids = train_ids[idx].to(device)
            mask = train_mask[idx].to(device)
            labels = train_labels[idx].to(device)

            embed_optimizer.zero_grad()
            loss = model(ids, mask, labels)
            loss.backward()
            embed_optimizer.step()
            # Block-cycling params are stepped and cleared inline by the
            # post-accumulate-grad hooks during backward().

            total_loss += loss.item()
            n_batches += 1
            global_step += 1

        avg_loss = total_loss / n_batches
        print(f"  epoch {epoch + 1}/{epochs}  avg_loss={avg_loss:.4f}  elapsed={time.perf_counter() - train_start:.1f}s")

    total_time = time.perf_counter() - train_start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0

    print("\nEvaluating...")
    model.eval()
    correct, total = 0, 0
    eval_batch_size = 128
    with torch.no_grad():
        for start in range(0, test_ids.size(0), eval_batch_size):
            ids = test_ids[start:start + eval_batch_size].to(device)
            mask = test_mask[start:start + eval_batch_size].to(device)
            labels = test_labels[start:start + eval_batch_size].to(device)
            pooled = model.encode(ids, mask)
            logits = pooled @ model.head.weight.t()
            preds = logits.argmax(dim=-1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    for h in hooks:
        h.remove()

    acc = correct / total * 100
    print("\n" + "=" * 80)
    print("REAL-DATA VALIDATION (BLOCK-CYCLING): BANKING77 (77-way intent classification)")
    print("=" * 80)
    print(f"Train examples: {n_train}   Test examples: {total}")
    print(f"Epochs: {epochs}   Total training time: {total_time:.1f}s")
    print(f"Final avg training loss: {avg_loss:.4f}")
    print(f"Test accuracy: {acc:.2f}%   (random baseline: {100 / num_classes:.2f}%)")
    print(f"Reference (old per-parameter BREADOptimizer scheme): 77.08% accuracy, 94.23 MB peak VRAM")
    if device.type == "cuda":
        print(f"Peak VRAM: {peak_vram:.2f} MB")
    print("=" * 80)


if __name__ == "__main__":
    main()
