"""
Build a larger local Qwen eval corpus from Project N documents.

The corpus is intentionally deterministic and split-labeled. It is not a public
benchmark; it is a repeatable local held-out corpus for testing the current
Project N compression path on more than a tiny scratch text file.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_FILES = (
    "research_prompt.md",
    "ROADMAP.md",
    "docs/qwen_recovery_sweep_2026-06-26.md",
    "docs/qwen_architecture_ablation_2026-06-26.md",
    "docs/qwen_distillation_objective_2026-06-26.md",
    "docs/qwen_hybrid_target_search_2026-06-26.md",
    "docs/windows_triton_recipe.md",
)
DEFAULT_PROMPT_RECORDS = (
    {
        "category": "baseline",
        "prompt": "What Qwen hybrid target is the current Project N baseline?",
        "expected": "The baseline is attention_gate: q_proj, k_proj, v_proj, o_proj, and gate_proj compressed with cached-lambda0 distillation weight 2.",
    },
    {
        "category": "baseline",
        "prompt": "Which Qwen projection families should remain full precision for now?",
        "expected": "The current baseline leaves up_proj, down_proj, embeddings, norms, and lm_head full precision.",
    },
    {
        "category": "training",
        "prompt": "Why does Project N use block cycling during Qwen recovery?",
        "expected": "Block cycling trains one layer block at a time so optimizer state stays bounded under the 6GB VRAM target.",
    },
    {
        "category": "training",
        "prompt": "What does cached-lambda0 teacher distillation compare the ternary model against?",
        "expected": "It caches logits from the same model at lambda 0 and trains the lambda 1 path to stay closer to that continuous teacher.",
    },
    {
        "category": "validation",
        "prompt": "Why should longer Project N training use held-out validation?",
        "expected": "Longer runs need held-out validation and best-checkpoint restore so improvements are not just training-set memorization.",
    },
    {
        "category": "validation",
        "prompt": "What should be measured besides language-model loss?",
        "expected": "Generation quality should be measured with prompts, expected answers, exact-substring rate, token overlap F1, and expected-token recall.",
    },
    {
        "category": "packing",
        "prompt": "What does the projection-only pack smoke isolate?",
        "expected": "It isolates whether packed BitLinear projection weights reload with nearly the same eval loss before adding E8 embedding quantization.",
    },
    {
        "category": "packing",
        "prompt": "How should E8 embedding compression be tested in the current plan?",
        "expected": "E8 embedding compression should be added as a separate artifact and compared against the projection-only packed model to measure its added damage.",
    },
    {
        "category": "vram",
        "prompt": "What is the Project N consumer-GPU memory target?",
        "expected": "The engineering target is to keep the Qwen compressed training and proof runs under 6144 MB of peak allocated VRAM.",
    },
    {
        "category": "architecture",
        "prompt": "Why did Project N stop trying full ternary everything for now?",
        "expected": "Full ternary everything lost too much quality; the evidence pointed to attention_gate as the useful hybrid baseline.",
    },
    {
        "category": "architecture",
        "prompt": "Which MLP projection joined attention in the current hybrid baseline?",
        "expected": "gate_proj joined the attention projections in the attention_gate target family.",
    },
    {
        "category": "architecture",
        "prompt": "Which MLP projections were identified as too damaging to compress in the current baseline?",
        "expected": "up_proj and down_proj are left full precision in the current baseline because MLP compression caused the largest loss.",
    },
    {
        "category": "evaluation",
        "prompt": "What does recovery above 70 percent mean in the Qwen smoke reports?",
        "expected": "It means the trained lambda 1 loss recovered more than 70 percent of the zero-shot ternary regression against the lambda 0 reference.",
    },
    {
        "category": "evaluation",
        "prompt": "Why is the larger corpus split-labeled?",
        "expected": "Split labels let training use train rows while validation and test rows remain held out for checkpoint selection and generation checks.",
    },
    {
        "category": "kernels",
        "prompt": "What packed inference bug was fixed during the hybrid proof?",
        "expected": "Packed bfloat16 inference needed activation tiles cast to float32 at the Triton dot boundary to match packed fp32 weights.",
    },
    {
        "category": "kernels",
        "prompt": "Why avoid division in Triton unpack kernels?",
        "expected": "Integer division is slow on GPUs, so replacing it with multiply and bit-shift style arithmetic improves packed unpack throughput.",
    },
    {
        "category": "objective",
        "prompt": "Why is loss alone not enough for the next Project N gate?",
        "expected": "Loss can improve while useful answers still degrade, so prompt generation quality must be checked separately.",
    },
    {
        "category": "objective",
        "prompt": "What should happen before longer training is trusted?",
        "expected": "Longer training should only run with explicit held-out validation, eval checkpoint selection, and best-checkpoint restore.",
    },
)


def _slug(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug or "record"


def split_for_index(index: int) -> str:
    bucket = index % 10
    if bucket < 7:
        return "train"
    if bucket < 9:
        return "validation"
    return "test"


def prompt_split_for_index(index: int) -> str:
    bucket = index % 5
    if bucket < 2:
        return "train"
    if bucket == 2:
        return "validation"
    return "test"


def chunk_words(text: str, *, target_words: int, stride_words: int) -> list[str]:
    words = re.findall(r"\S+", text)
    if not words:
        return []
    if len(words) <= target_words:
        return [" ".join(words)]
    chunks = []
    last_start = max(0, len(words) - target_words)
    for start in range(0, last_start + 1, stride_words):
        chunks.append(" ".join(words[start : start + target_words]))
    if chunks and chunks[-1] != " ".join(words[last_start : last_start + target_words]):
        chunks.append(" ".join(words[last_start : last_start + target_words]))
    return chunks


def build_corpus_records(
    source_texts: dict[str, str],
    *,
    prompt_records: tuple[dict[str, str], ...] | list[dict[str, str]] = DEFAULT_PROMPT_RECORDS,
    target_words: int = 72,
    stride_words: int = 48,
) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for source_name, text in sorted(source_texts.items()):
        for chunk_idx, chunk in enumerate(chunk_words(text, target_words=target_words, stride_words=stride_words)):
            record_idx = len(records)
            records.append({
                "id": f"doc-{_slug(source_name)}-{chunk_idx:04d}",
                "split": split_for_index(record_idx),
                "category": "project_doc",
                "source": source_name,
                "text": chunk,
            })

    for prompt_idx, prompt_record in enumerate(prompt_records):
        records.append({
            "id": f"qa-{prompt_idx:04d}-{_slug(prompt_record['category'])}",
            "split": prompt_split_for_index(prompt_idx),
            "category": prompt_record["category"],
            "prompt": prompt_record["prompt"],
            "expected": prompt_record["expected"],
        })
    return records


def assert_min_records(records: list[dict[str, object]], *, minimum: int) -> None:
    if len(records) < minimum:
        raise ValueError(f"Eval corpus is too small: got {len(records)} records, need at least {minimum}.")


def read_default_source_texts(root: Path) -> dict[str, str]:
    source_texts: dict[str, str] = {}
    for rel_path in DEFAULT_SOURCE_FILES:
        path = root / rel_path
        if path.exists():
            source_texts[rel_path] = path.read_text(encoding="utf-8")
    if not source_texts:
        raise ValueError(f"No source files were found under {root}.")
    return source_texts


def write_jsonl(records: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps(record, ensure_ascii=True, sort_keys=True) for record in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(PROJECT_ROOT))
    parser.add_argument("--out", default="benchmarks/qwen_eval_corpus_v1.jsonl")
    parser.add_argument("--min-records", type=int, default=120)
    parser.add_argument("--target-words", type=int, default=72)
    parser.add_argument("--stride-words", type=int, default=48)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = Path(args.root).resolve()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = root / out_path
    records = build_corpus_records(
        read_default_source_texts(root),
        target_words=args.target_words,
        stride_words=args.stride_words,
    )
    assert_min_records(records, minimum=args.min_records)
    write_jsonl(records, out_path)
    splits = {split: sum(1 for row in records if row["split"] == split) for split in ("train", "validation", "test")}
    print(f"Wrote {len(records)} records to {out_path}")
    print(f"Splits: {splits}")


if __name__ == "__main__":
    main()
