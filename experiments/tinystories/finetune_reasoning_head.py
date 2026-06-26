"""
Continues training branchA/branchB with the new repetition-detection
auxiliary head active (aux_loss_weight > 0), targeting the specific
entity-confusion failure mode found by direct prompt evaluation. Existing
checkpoints load with strict=False since they predate repetition_head -
it's freshly initialized, everything else resumes from the real trained
weights.
"""
import os
import sys
import time
import argparse
import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:256")

from model import BitTinyStoriesLM
from train import load_tokenizer, build_token_stream, chunk_ids, evaluate, generate_sample, lr_schedule
from datasets import load_dataset

HERE = os.path.dirname(__file__)
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)
LR = 5e-4
AUX_LOSS_WEIGHT = 0.1
REPETITION_LOOKBACK = 20


def log(msg, log_path):
    print(msg, flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-ckpt", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--train-hours", type=float, default=0.5)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)
    log_path = os.path.join(args.out_dir, "train_log.txt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Device: {device}  source={args.source_ckpt}  out={args.out_dir}", log_path)

    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()

    log("Loading TinyStories...", log_path)
    ds = load_dataset("roneneldan/TinyStories")
    train_ids = build_token_stream(tokenizer, ds["train"]["text"])
    val_ids = build_token_stream(tokenizer, ds["validation"]["text"][:2000])
    train_chunks = chunk_ids(train_ids, 256)
    val_chunks = chunk_ids(val_ids, 256)[:80]
    log(f"Train chunks: {train_chunks.shape}  Val chunks: {val_chunks.shape}", log_path)

    model = BitTinyStoriesLM(vocab_size=vocab_size, scaling_mode="median",
                              use_checkpoint=False, **MODEL_CONFIG).to(device)
    ckpt = torch.load(args.source_ckpt, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    log(f"Loaded source checkpoint. Missing keys (expected: repetition_head.*): {missing}", log_path)
    assert all("repetition_head" in k for k in missing), f"unexpected missing keys: {missing}"
    assert not unexpected, f"unexpected extra keys: {unexpected}"
    model.set_lambda(1.0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)

    n_train = train_chunks.size(0)
    batch_size = args.batch_size
    deadline = time.perf_counter() + args.train_hours * 3600
    step = 0
    est_total_steps = max(1000, int(args.train_hours * 3600 / 0.3))

    torch.cuda.reset_peak_memory_stats() if device.type == "cuda" else None
    log(f"\nStarting fine-tune with repetition head (aux_weight={AUX_LOSS_WEIGHT}, "
        f"lookback={REPETITION_LOOKBACK}, budget={args.train_hours}h)...", log_path)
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

        optimizer.zero_grad()
        _, loss = model(batch, labels=batch, aux_loss_weight=AUX_LOSS_WEIGHT,
                         repetition_lookback=REPETITION_LOOKBACK)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step % 50 == 0:
            elapsed = time.perf_counter() - train_start
            log(f"step {step}  loss={loss.item():.4f}  lr={lr:.2e}  elapsed={elapsed / 60:.1f}min", log_path)

        if step % 250 == 0 and step > 0:
            torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
                       os.path.join(args.out_dir, "latest.pt"))
            if device.type == "cuda":
                torch.cuda.empty_cache()

        if step % 500 == 0 and step > 0:
            ppl = evaluate(model, val_chunks, device)
            sample = generate_sample(model, tokenizer, device)
            log(f"  [eval] step {step}  val_perplexity={ppl:.2f}", log_path)
            log(f"  [sample] {sample!r}", log_path)

        step += 1

    total_time = time.perf_counter() - train_start
    final_ppl = evaluate(model, val_chunks, device)
    final_sample = generate_sample(model, tokenizer, device, max_new_tokens=100)
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
               os.path.join(args.out_dir, "final.pt"))

    log("\n" + "=" * 80, log_path)
    log("FINE-TUNE WITH REASONING HEAD RESULT", log_path)
    log("=" * 80, log_path)
    log(f"Total steps: {step}   Total time: {total_time / 60:.1f} min", log_path)
    log(f"Final validation perplexity: {final_ppl:.2f}", log_path)
    log(f"Final sample: {final_sample!r}", log_path)
    log("=" * 80, log_path)


if __name__ == "__main__":
    main()
