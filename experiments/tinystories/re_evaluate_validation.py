"""
Re-evaluates the Phase 5 shared-ancestor branch models and merged models
on both the first 80 validation chunks (for direct comparison with E:\\N\\ROADMAP.md)
and the full TinyStories validation set (to get true generalization perplexity).
"""
import os
import time
import torch
import numpy as np
from datasets import load_dataset

from model import BitTinyStoriesLM
from train import load_tokenizer, evaluate, build_token_stream, chunk_ids, generate_sample

HERE = os.path.dirname(__file__)
TMP_DIR = os.path.join(HERE, "checkpoints_merge_tmp2")
MODEL_CONFIG = dict(max_seq_len=256, d_model=768, n_heads=12, n_layers=8, d_hidden=3072)

# Models to evaluate
MODELS_TO_EVAL = {
    "Branch A alone": os.path.join(TMP_DIR, "branchA_model_only.pt"),
    "Branch B alone": os.path.join(TMP_DIR, "branchB_model_only.pt"),
    "SLERP merge": os.path.join(TMP_DIR, "merged_slerp.pt"),
    "Scale-aware SLERP merge": os.path.join(TMP_DIR, "merged_scale_aware_slerp.pt"),
    "DARE-TIES merge": os.path.join(TMP_DIR, "merged_ties.pt")
}

def build_model(vocab_size, device):
    return BitTinyStoriesLM(vocab_size=vocab_size, scaling_mode="median",
                             use_checkpoint=False, **MODEL_CONFIG).to(device)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    print("Loading tokenizer...")
    tokenizer = load_tokenizer()
    vocab_size = tokenizer.get_vocab_size()
    
    print("Loading TinyStories validation dataset...")
    ds = load_dataset("roneneldan/TinyStories")
    val_texts = ds["validation"]["text"]
    print(f"Loaded {len(val_texts)} validation examples.")
    
    print("Tokenizing full validation set...")
    t0 = time.perf_counter()
    val_ids = build_token_stream(tokenizer, val_texts)
    print(f"Tokenized in {time.perf_counter() - t0:.1f}s - total val tokens: {len(val_ids):,}")
    
    # 1. Build the first 80 chunks eval set
    val_ids_80 = build_token_stream(tokenizer, val_texts[:2000])
    val_chunks_80 = chunk_ids(val_ids_80, 256)[:80]
    print(f"First-80-chunks shape: {val_chunks_80.shape}")
    
    # 2. Build the full chunks eval set
    val_chunks_full = chunk_ids(val_ids, 256)
    print(f"Full-val-chunks shape: {val_chunks_full.shape}")
    
    results = {}
    
    for name, path in MODELS_TO_EVAL.items():
        if not os.path.exists(path):
            print(f"\n[WARNING] Checkpoint {name} not found at {path}")
            continue
            
        print(f"\nEvaluating {name}...")
        model = build_model(vocab_size, device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=False)
        model.eval()
        
        # Evaluate on 80 chunks
        print("  Evaluating on first 80 chunks...")
        ppl_80 = evaluate(model, val_chunks_80, device, batch_size=16)
        
        # Evaluate on full set
        print("  Evaluating on full validation set...")
        t_start = time.perf_counter()
        # Using a larger batch size for the full evaluation to speed things up
        ppl_full = evaluate(model, val_chunks_full, device, batch_size=64)
        t_eval = time.perf_counter() - t_start
        print(f"  Completed full eval in {t_eval:.1f}s")
        
        # Generate sample
        sample = generate_sample(model, tokenizer, device)
        print(f"  Perplexity (80 chunks): {ppl_80:.4f}")
        print(f"  Perplexity (full val):  {ppl_full:.4f}")
        print(f"  Sample: {sample!r}")
        
        results[name] = {
            "ppl_80": ppl_80,
            "ppl_full": ppl_full,
            "sample": sample
        }
        
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
            
    # Print results summary table
    print("\n" + "=" * 100)
    print(f"{'Model Name':<30} | {'PPL (80 chunks)':<20} | {'PPL (Full Validation)':<25}")
    print("-" * 100)
    for name, res in results.items():
        print(f"{name:<30} | {res['ppl_80']:<20.4f} | {res['ppl_full']:<25.4f}")
    print("=" * 100)

if __name__ == "__main__":
    main()
