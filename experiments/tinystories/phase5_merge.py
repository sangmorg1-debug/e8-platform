"""
Phase 5 of ROADMAP.md: SLERP and DARE-TIES merge on two real, independently
trained checkpoints (not synthetic tensors) - the main model (median
scaling, perplexity 9.11) and variant2 (mean scaling, different seed,
perplexity 21.89). Same architecture/shapes throughout, so the merge is
well-defined; evaluates whether merging recovers something better than
either source, or worse than both.
"""
import os
import torch

from model import BitTinyStoriesLM
from train import load_tokenizer, evaluate, build_token_stream, chunk_ids, generate_sample
from neuro_symbolic import slerp, ties_merge_weights, out_of_core_merge
from datasets import load_dataset

HERE = os.path.dirname(__file__)
MAIN_CKPT = os.path.join(HERE, "checkpoints", "final.pt")
VARIANT2_CKPT = os.path.join(HERE, "checkpoints_variant2", "final.pt")
TMP_DIR = os.path.join(HERE, "checkpoints_merge_tmp")
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)


def extract_model_only(ckpt_path: str, out_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    torch.save(ckpt["model"], out_path)


def build_model(vocab_size, device, scaling_mode="median"):
    return BitTinyStoriesLM(vocab_size=vocab_size, scaling_mode=scaling_mode,
                             use_checkpoint=False, **MODEL_CONFIG).to(device)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(TMP_DIR, exist_ok=True)
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()

    print("Extracting plain model-only state dicts for the merge utilities...")
    main_only = os.path.join(TMP_DIR, "main_model_only.pt")
    variant2_only = os.path.join(TMP_DIR, "variant2_model_only.pt")
    extract_model_only(MAIN_CKPT, main_only)
    extract_model_only(VARIANT2_CKPT, variant2_only)

    print("Building eval set...")
    ds = load_dataset("roneneldan/TinyStories")
    val_ids = build_token_stream(tokenizer, ds["validation"]["text"][:2000])
    val_chunks = chunk_ids(val_ids, 256)[:80]

    print("\n=== Baselines ===")
    main_model = build_model(vocab_size, device, scaling_mode="median")
    main_model.load_state_dict(torch.load(main_only, map_location=device, weights_only=True))
    main_model.eval()
    main_ppl = evaluate(main_model, val_chunks, device)
    print(f"Main model (median scaling) perplexity: {main_ppl:.2f}")

    variant2_model = build_model(vocab_size, device, scaling_mode="mean")
    variant2_model.load_state_dict(torch.load(variant2_only, map_location=device, weights_only=True))
    variant2_model.eval()
    variant2_ppl = evaluate(variant2_model, val_chunks, device)
    print(f"Variant2 model (mean scaling) perplexity: {variant2_ppl:.2f}")
    del main_model, variant2_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== SLERP merge (t=0.5) ===")
    slerp_path = os.path.join(TMP_DIR, "merged_slerp.pt")
    out_of_core_merge(main_only, [variant2_only], slerp_path, merge_type="slerp", t=0.5)
    for mode in ["median", "mean"]:
        m = build_model(vocab_size, device, scaling_mode=mode)
        m.load_state_dict(torch.load(slerp_path, map_location=device, weights_only=True))
        m.eval()
        ppl = evaluate(m, val_chunks, device)
        sample = generate_sample(m, tokenizer, device)
        print(f"SLERP merge, evaluated with scaling_mode={mode}: perplexity={ppl:.2f}")
        print(f"  sample: {sample!r}")
        del m
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== DARE-TIES merge ===")
    ties_path = os.path.join(TMP_DIR, "merged_ties.pt")
    out_of_core_merge(main_only, [variant2_only], ties_path, merge_type="ties",
                       ties_threshold=0.2, ties_drop_prob=0.1)
    for mode in ["median", "mean"]:
        m = build_model(vocab_size, device, scaling_mode=mode)
        m.load_state_dict(torch.load(ties_path, map_location=device, weights_only=True))
        m.eval()
        ppl = evaluate(m, val_chunks, device)
        sample = generate_sample(m, tokenizer, device)
        print(f"DARE-TIES merge, evaluated with scaling_mode={mode}: perplexity={ppl:.2f}")
        print(f"  sample: {sample!r}")
        del m

    print("\n" + "=" * 80)
    print("PHASE 5 SUMMARY")
    print("=" * 80)
    print(f"Main model alone:      {main_ppl:.2f}")
    print(f"Variant2 model alone:  {variant2_ppl:.2f}")
    print("(merged results printed above)")
    print("=" * 80)


if __name__ == "__main__":
    main()
