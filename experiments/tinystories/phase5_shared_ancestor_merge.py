"""
Follow-up to phase5_merge.py: tests SLERP/scale-aware-SLERP/DARE-TIES on two
checkpoints that DO share a common ancestor (branchA and branchB both forked
from checkpoints/final.pt, step 8427, then trained for 45 more minutes each
with different seeds - identical starting weights AND optimizer state,
diverging only via data-shuffling order). This is the scenario these merge
tools are actually designed for, unlike phase5_merge.py's independently-
initialized comparison (which correctly failed).
"""
import os
import torch

from model import BitTinyStoriesLM
from train import load_tokenizer, evaluate, build_token_stream, chunk_ids, generate_sample
from neuro_symbolic import slerp, scale_aware_slerp, ties_merge_weights, out_of_core_merge
from datasets import load_dataset

HERE = os.path.dirname(__file__)
ANCESTOR_CKPT = os.path.join(HERE, "checkpoints", "final.pt")
BRANCH_A_CKPT = os.path.join(HERE, "checkpoints_branchA", "final.pt")
BRANCH_B_CKPT = os.path.join(HERE, "checkpoints_branchB", "final.pt")
TMP_DIR = os.path.join(HERE, "checkpoints_merge_tmp2")
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)


def extract_model_only(ckpt_path: str, out_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    torch.save(ckpt["model"], out_path)


def build_model(vocab_size, device):
    return BitTinyStoriesLM(vocab_size=vocab_size, scaling_mode="median",
                             use_checkpoint=False, **MODEL_CONFIG).to(device)


def eval_checkpoint(path, vocab_size, device, val_chunks, tokenizer, label):
    m = build_model(vocab_size, device)
    m.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    m.eval()
    ppl = evaluate(m, val_chunks, device)
    sample = generate_sample(m, tokenizer, device)
    print(f"{label}: perplexity={ppl:.2f}")
    print(f"  sample: {sample!r}")
    del m
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return ppl


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(TMP_DIR, exist_ok=True)
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()

    print("Extracting plain model-only state dicts...")
    a_only = os.path.join(TMP_DIR, "branchA_model_only.pt")
    b_only = os.path.join(TMP_DIR, "branchB_model_only.pt")
    extract_model_only(BRANCH_A_CKPT, a_only)
    extract_model_only(BRANCH_B_CKPT, b_only)

    print("Building eval set...")
    ds = load_dataset("roneneldan/TinyStories")
    val_ids = build_token_stream(tokenizer, ds["validation"]["text"][:2000])
    val_chunks = chunk_ids(val_ids, 256)[:80]

    print("\n=== Baselines (shared ancestor, 45min divergent continuations) ===")
    a_ppl = eval_checkpoint(a_only, vocab_size, device, val_chunks, tokenizer, "Branch A alone")
    b_ppl = eval_checkpoint(b_only, vocab_size, device, val_chunks, tokenizer, "Branch B alone")

    results = {}
    for method, fn_name in [("slerp", "slerp"), ("scale_aware_slerp", "scale_aware_slerp"), ("ties", "ties")]:
        print(f"\n=== {method} merge ===")
        out_path = os.path.join(TMP_DIR, f"merged_{method}.pt")
        if method == "ties":
            out_of_core_merge(a_only, [b_only], out_path, merge_type="ties", ties_threshold=0.2, ties_drop_prob=0.1)
        else:
            out_of_core_merge(a_only, [b_only], out_path, merge_type=method, t=0.5)
        results[method] = eval_checkpoint(out_path, vocab_size, device, val_chunks, tokenizer, f"{method} merge (t=0.5)")

    print("\n" + "=" * 80)
    print("PHASE 5 (SHARED ANCESTOR) SUMMARY")
    print("=" * 80)
    print(f"Branch A alone:        {a_ppl:.2f}")
    print(f"Branch B alone:        {b_ppl:.2f}")
    for method, ppl in results.items():
        better = "BETTER than both branches" if ppl < min(a_ppl, b_ppl) else (
            "between branches" if ppl < max(a_ppl, b_ppl) else "WORSE than both branches")
        print(f"{method:<20}: {ppl:.2f}  ({better})")
    print("=" * 80)


if __name__ == "__main__":
    main()
