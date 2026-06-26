"""
Trains a BPE tokenizer on Simple English Wikipedia. Larger vocab than the
TinyStories experiment (16,384 vs 8,192) since real-world topic breadth
(place names, dates, technical terms, biographical names) needs more
distinct tokens than TinyStories' deliberately narrow children's-story
vocabulary - this is the "richer dataset + bigger vocabulary" direction,
the actual capability expansion over the TinyStories experiment.
"""
import os
from datasets import load_dataset
from tokenizers import ByteLevelBPETokenizer

VOCAB_SIZE = 16384
OUT_DIR = os.path.join(os.path.dirname(__file__), "tokenizer")


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print("Loading Simple English Wikipedia...")
    ds = load_dataset("wikimedia/wikipedia", "20231101.simple")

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
    sample = "Dublin is the capital of the Republic of Ireland, on the river Liffey."
    encoded = reloaded.encode(sample)
    decoded = reloaded.decode(encoded.ids)
    print(f"Sample: {sample}")
    print(f"Token count: {len(encoded.ids)}")
    print(f"Decoded matches original: {decoded.strip() == sample.strip()}")


if __name__ == "__main__":
    main()
