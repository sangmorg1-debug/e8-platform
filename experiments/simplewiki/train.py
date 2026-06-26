"""
From-scratch training of BitWikiLM on Simple English Wikipedia - the
"richer dataset + bigger vocabulary" capability expansion over the
TinyStories experiment. Carries over every real bug fix found training
TinyStories: allocator fragmentation (max_split_size_mb), the Python-list
RAM blowup (memory-safe uint16 tokenization), and periodic checkpointing.

Evaluates on the FULL validation split from the start, not a small subset -
experiments/tinystories/ROADMAP.md documents a real bug where evaluating on
only the first 80 chunks of a 2,000-example slice gave a 25-35% optimistic
perplexity versus the true full-validation-set number.
"""
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import time
import argparse
import numpy as np
import torch
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

from model import BitWikiLM

HERE = os.path.dirname(__file__)
TOKENIZER_DIR = os.path.join(HERE, "tokenizer")
CHECKPOINT_DIR = os.path.join(HERE, "checkpoints")
LOG_PATH = os.path.join(HERE, os.environ.get("TRAIN_LOG_NAME", "train_log.txt"))

SEQ_LEN = 256
D_MODEL = 768
N_HEADS = 12
N_LAYERS = 8
D_HIDDEN = 3072

LR = 1.5e-3
WARMUP_STEPS = 200
LAMBDA_RAMP_STEPS = 500
GRAD_CLIP = 1.0

VAL_FRACTION = 0.02  # held out from the end of the (fixed-order) article list

SAMPLE_PROMPT = "Dublin is the capital of"


def log(msg: str):
    print(msg, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def load_tokenizer():
    return ByteLevelBPETokenizer(
        os.path.join(TOKENIZER_DIR, "vocab.json"),
        os.path.join(TOKENIZER_DIR, "merges.txt"),
    )


def build_token_stream(tokenizer, texts, batch_size=1000):
    """Memory-safe tokenization - accumulates uint16 numpy arrays per batch
    instead of one giant Python list (the original TinyStories run hit a
    real 13GB+ RAM blowup from exactly this pattern; vocab_size<=65535 fits
    uint16 easily)."""
    eos_id = tokenizer.token_to_id("<eos>")
    batch_arrays = []
    batch = []

    def flush():
        if not batch:
            return
        flat = []
        for enc in tokenizer.encode_batch(batch):
            flat.append(np.array(enc.ids, dtype=np.uint16))
            flat.append(np.array([eos_id], dtype=np.uint16))
        batch_arrays.append(np.concatenate(flat))
        batch.clear()

    for t in texts:
        batch.append(t.strip())
        if len(batch) >= batch_size:
            flush()
    flush()

    return np.concatenate(batch_arrays)


def chunk_ids(ids, seq_len):
    n_chunks = len(ids) // seq_len
    t = torch.from_numpy(ids[: n_chunks * seq_len].astype(np.int64))
    return t.view(-1, seq_len)


def lr_schedule(step, total_steps):
    if step < WARMUP_STEPS:
        return LR * step / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
    return LR * 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159265)).item())


def lambda_schedule(step):
    return min(1.0, step / LAMBDA_RAMP_STEPS)


@torch.no_grad()
def generate_sample(model, tokenizer, device, max_new_tokens=60):
    model.eval()
    ids = tokenizer.encode(SAMPLE_PROMPT).ids
    ids = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    for _ in range(max_new_tokens):
        if ids.size(1) >= model.max_seq_len:
            break
        logits, _ = model(ids)
        next_id = logits[0, -1].argmax().item()
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    model.train()
    return tokenizer.decode(ids[0].tolist())


@torch.no_grad()
def evaluate(model, eval_chunks, device, batch_size=4):
    model.eval()
    total_loss, n_batches = 0.0, 0
    for i in range(0, eval_chunks.size(0), batch_size):
        batch = eval_chunks[i:i + batch_size].to(device)
        _, loss = model(batch, labels=batch)
        total_loss += loss.item()
        n_batches += 1
    model.train()
    return torch.exp(torch.tensor(total_loss / n_batches)).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-hours", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--use-checkpoint", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--scaling-mode", type=str, default="median", choices=["mean", "median"])
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--use-qat-embedding", action="store_true", default=False)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log(f"scaling_mode={args.scaling_mode}  checkpoint_dir={checkpoint_dir}  seed={args.seed}  use_qat_embedding={args.use_qat_embedding}")

    log("Loading tokenizer...")
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    log(f"Vocab size: {vocab_size}")

    log("Loading Simple English Wikipedia...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple")
    all_texts = ds["train"]["text"]
    n_val = int(len(all_texts) * VAL_FRACTION)
    train_texts = all_texts[:-n_val]
    val_texts = all_texts[-n_val:]
    log(f"Articles: {len(all_texts):,} total -> {len(train_texts):,} train / {len(val_texts):,} val "
        f"(held out, last {VAL_FRACTION*100:.0f}%)")

    log(f"Tokenizing {len(train_texts)} train articles and {len(val_texts)} val articles...")
    t0 = time.perf_counter()
    train_ids = build_token_stream(tokenizer, train_texts)
    val_ids = build_token_stream(tokenizer, val_texts)
    log(f"Tokenized in {time.perf_counter() - t0:.1f}s - train tokens: {len(train_ids):,}  val tokens: {len(val_ids):,}")

    train_chunks = chunk_ids(train_ids, SEQ_LEN)
    val_chunks = chunk_ids(val_ids, SEQ_LEN)
    log(f"Train chunks: {train_chunks.shape}  Val chunks (FULL val set, not a subset): {val_chunks.shape}")

    model = BitWikiLM(
        vocab_size=vocab_size, max_seq_len=SEQ_LEN, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_hidden=D_HIDDEN, use_checkpoint=args.use_checkpoint,
        scaling_mode=args.scaling_mode, use_qat_embedding=args.use_qat_embedding,
    ).to(device)
    log(f"Model parameters: {model.num_parameters():,} ({model.num_parameters() / 1e6:.1f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    step = 0
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    if args.resume and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        step = ckpt["step"]
        log(f"Resumed from {latest_path} at step {step}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    n_train = train_chunks.size(0)
    batch_size = args.batch_size
    deadline = time.perf_counter() + args.train_hours * 3600
    est_total_steps = max(1000, step + int(args.train_hours * 3600 / 0.3))

    log(f"\nStarting training (budget: {args.train_hours}h, batch_size={batch_size}, seq_len={SEQ_LEN})...")
    train_start = time.perf_counter()
    perm = torch.randperm(n_train)
    perm_idx = 0
    while time.perf_counter() < deadline:
        if perm_idx + batch_size > n_train:
            perm = torch.randperm(n_train)
            perm_idx = 0
        idx = perm[perm_idx: perm_idx + batch_size]
        perm_idx += batch_size

        batch = train_chunks[idx].to(device)
        lr = lr_schedule(step, est_total_steps)
        for g in optimizer.param_groups:
            g["lr"] = lr
        model.set_lambda(lambda_schedule(step))

        optimizer.zero_grad()
        _, loss = model(batch, labels=batch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()

        if step % 50 == 0:
            elapsed = time.perf_counter() - train_start
            log(f"step {step}  loss={loss.item():.4f}  lr={lr:.2e}  lambda={lambda_schedule(step):.2f}  "
                f"elapsed={elapsed / 60:.1f}min")

        if step % 250 == 0 and step > 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                       os.path.join(checkpoint_dir, "latest.pt"))
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % 1000 == 0 and step > 0:
            # Full validation set, not a subset - real generalization signal,
            # at the cost of being slower to compute than the old [:80] check.
            ppl = evaluate(model, val_chunks, device)
            sample = generate_sample(model, tokenizer, device)
            log(f"  [eval] step {step}  val_perplexity={ppl:.2f} (full val set, {val_chunks.size(0)} chunks)")
            log(f"  [sample] {sample!r}")

        step += 1

    total_time = time.perf_counter() - train_start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0

    final_ppl = evaluate(model, val_chunks, device)
    final_sample = generate_sample(model, tokenizer, device, max_new_tokens=100)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
               os.path.join(checkpoint_dir, "final.pt"))

    log("\n" + "=" * 80)
    log("SIMPLEWIKI FROM-SCRATCH TRAINING RESULT")
    log("=" * 80)
    log(f"Total steps: {step}   Total time: {total_time / 60:.1f} min")
    log(f"Final validation perplexity (full val set): {final_ppl:.2f}")
    log(f"Peak VRAM: {peak_vram:.2f} MB")
    log(f"Final sample generation: {final_sample!r}")
    log("=" * 80)


if __name__ == "__main__":
    main()
