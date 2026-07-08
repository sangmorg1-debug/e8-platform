"""
Trains a small BPE tokenizer directly on TinyStories text. Per the TinyStories
literature (restricting to the top ~8-10K tokens improves small-model
coherence vs. a full 50K-vocab tokenizer), we train a dedicated small-vocab
tokenizer instead of reusing a large pretrained one.
"""
import os
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

VOCAB_SIZE = 8192
OUT_DIR = os.path.join(os.path.dirname(__file__), "tokenizer")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading TinyStories...")
    ds = load_dataset("roneneldan/TinyStories")

    corpus_path = os.path.join(OUT_DIR, "corpus.txt")
    print(f"Writing training corpus to {corpus_path}...")
    with open(corpus_path, "w", encoding="utf-8") as f:
        for ex in ds["train"]:
            f.write(ex["text"].strip() + "\n")

    print(f"Training BPE tokenizer (vocab_size={VOCAB_SIZE})...")
    tokenizer = ByteLevelBPETokenizer()
    tokenizer.train(
        files=[corpus_path],
        vocab_size=VOCAB_SIZE,
        min_frequency=2,
        special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"],
    )
    tokenizer.save_model(OUT_DIR)
    print(f"Saved tokenizer to {OUT_DIR}")

    os.remove(corpus_path)

    # Smoke test
    from tokenizers import ByteLevelBPETokenizer as Reload
    reloaded = Reload(os.path.join(OUT_DIR, "vocab.json"), os.path.join(OUT_DIR, "merges.txt"))
    sample = "One day, a little girl named Lily found a needle in her room."
    encoded = reloaded.encode(sample)
    decoded = reloaded.decode(encoded.ids)
    print(f"Sample: {sample}")
    print(f"Token count: {len(encoded.ids)}")
    print(f"Decoded matches original: {decoded.strip() == sample.strip()}")


if __name__ == "__main__":
    main()
