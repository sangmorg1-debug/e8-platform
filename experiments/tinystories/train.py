"""
From-scratch training of BitTinyStoriesLM on the real TinyStories dataset.
This is the actual original goal of the neuro_symbolic project: train a
ternary BitNet-style model from scratch under a constrained VRAM budget,
not retrofit quantization onto an existing pretrained model.
"""
import os

# Must be set before CUDA initializes. Mitigates the allocator fragmentation
# that caused a real OOM crash at step ~1200 of a long checkpointed run.
# expandable_segments (PyTorch's first-recommended fix) is NOT supported on
# Windows ("expandable_segments not supported on this platform" - confirmed
# directly) - max_split_size_mb is the older, Windows-compatible knob.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

import time
import argparse
import numpy as np
import torch
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

from model import BitTinyStoriesLM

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
LAMBDA_RAMP_STEPS = 500  # quantization ramp completes early, then trains fully ternary
GRAD_CLIP = 1.0

SAMPLE_PROMPT = "Once upon a time, there was a little"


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
    """
    Tokenizes the full corpus into one flat array of token ids.

    Previous version accumulated into a plain Python list of ~468M ints -
    CPython int objects carry ~28+ bytes of overhead each, so that list alone
    cost 13GB+ transiently, and CPython's allocator doesn't reliably return
    freed arena memory to the OS, so that bloat persisted for the rest of the
    process's life and starved everything that ran afterward (this is what
    caused a real hang: system RAM dropped to ~487MB free out of 16GB,
    confirmed by killing the process and watching free memory jump back to
    7.3GB instantly). vocab_size=8192 fits easily in uint16 (max 65535), and
    concatenating per-batch instead of extending one giant list keeps peak
    memory in the hundreds of MB instead of double-digit GB.
    """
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
def evaluate(model, eval_chunks, device, batch_size=16):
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-train-examples", type=int, default=None,
                         help="Cap on TinyStories examples to tokenize (None = full dataset)")
    parser.add_argument("--use-checkpoint", action="store_true", default=True)
    parser.add_argument("--resume", action="store_true", default=False,
                         help="Resume from checkpoints/latest.pt, continuing the step counter so "
                              "LR/lambda schedules don't reset (a model already fully ternary at "
                              "lambda=1 should not have lambda ramp back down to 0 on resume).")
    parser.add_argument("--scaling-mode", type=str, default="median", choices=["mean", "median"])
    parser.add_argument("--checkpoint-dir", type=str, default=CHECKPOINT_DIR)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    checkpoint_dir = args.checkpoint_dir
    os.makedirs(checkpoint_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}")
    if device.type == "cuda":
        log(f"GPU: {torch.cuda.get_device_name(0)}  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    log(f"scaling_mode={args.scaling_mode}  checkpoint_dir={checkpoint_dir}  seed={args.seed}")

    log("Loading tokenizer...")
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    log(f"Vocab size: {vocab_size}")

    log("Loading TinyStories...")
    ds = load_dataset("roneneldan/TinyStories")
    train_texts = ds["train"]["text"]
    val_texts = ds["validation"]["text"]
    if args.max_train_examples:
        train_texts = train_texts[: args.max_train_examples]

    log(f"Tokenizing {len(train_texts)} train examples and {len(val_texts)} val examples...")
    t0 = time.perf_counter()
    train_ids = build_token_stream(tokenizer, train_texts)
    val_ids = build_token_stream(tokenizer, val_texts[:2000])
    log(f"Tokenized in {time.perf_counter() - t0:.1f}s - train tokens: {len(train_ids):,}  val tokens: {len(val_ids):,}")

    train_chunks = chunk_ids(train_ids, SEQ_LEN)
    val_chunks = chunk_ids(val_ids, SEQ_LEN)
    log(f"Train chunks: {train_chunks.shape}  Val chunks: {val_chunks.shape}")

    model = BitTinyStoriesLM(
        vocab_size=vocab_size, max_seq_len=SEQ_LEN, d_model=D_MODEL, n_heads=N_HEADS,
        n_layers=N_LAYERS, d_hidden=D_HIDDEN, use_checkpoint=args.use_checkpoint,
        scaling_mode=args.scaling_mode,
    ).to(device)
    log(f"Model parameters: {model.num_parameters():,} ({model.num_parameters() / 1e6:.1f}M)")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    step = 0
    latest_path = os.path.join(checkpoint_dir, "latest.pt")
    if args.resume and os.path.exists(latest_path):
        ckpt = torch.load(latest_path, map_location=device)
        if "model" in ckpt and "step" in ckpt:
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            step = ckpt["step"]
        else:
            # Old checkpoint format (raw state_dict, no step/optimizer saved) -
            # from before resume support existed. Known step from the log for
            # the one real checkpoint in this state: 1000.
            model.load_state_dict(ckpt)
            step = 1000
            log("Loaded old-format checkpoint (no optimizer/step saved) - "
                "optimizer momentum restarts fresh, step set from log inspection.")
        log(f"Resumed from {latest_path} at step {step}")

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    n_train = train_chunks.size(0)
    batch_size = args.batch_size
    deadline = time.perf_counter() + args.train_hours * 3600
    # Rough total-step estimate for the cosine LR schedule (re-derived from deadline as we go).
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

        # Checkpoint more often than eval/sample (cheap insurance against
        # losing progress to a crash, like the OOM that hit step ~1200 of
        # the previous run before this fragmentation fix was in place).
        if step % 250 == 0 and step > 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                       os.path.join(checkpoint_dir, "latest.pt"))
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % 500 == 0 and step > 0:
            ppl = evaluate(model, val_chunks, device)
            sample = generate_sample(model, tokenizer, device)
            log(f"  [eval] step {step}  val_perplexity={ppl:.2f}")
            log(f"  [sample] {sample!r}")

        step += 1

    total_time = time.perf_counter() - train_start
    peak_vram = torch.cuda.max_memory_allocated() / (1024 * 1024) if device.type == "cuda" else 0.0

    final_ppl = evaluate(model, val_chunks, device)
    final_sample = generate_sample(model, tokenizer, device, max_new_tokens=100)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
               os.path.join(checkpoint_dir, "final.pt"))

    log("\n" + "=" * 80)
    log("FROM-SCRATCH TRAINING RESULT")
    log("=" * 80)
    log(f"Total steps: {step}   Total time: {total_time / 60:.1f} min")
    log(f"Final validation perplexity: {final_ppl:.2f}")
    log(f"Peak VRAM: {peak_vram:.2f} MB")
    log(f"Final sample generation: {final_sample!r}")
    log("=" * 80)


if __name__ == "__main__":
    main()
