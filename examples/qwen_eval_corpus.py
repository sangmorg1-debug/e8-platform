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


class _HeldoutNaturalQaAction(argparse.Action):
    """Enable the default held-out natural QA validation slice."""

    def __call__(self, parser, namespace, values, option_string=None) -> None:
        setattr(namespace, "include_natural_qa", True)
        setattr(namespace, "natural_qa_val_count", 8)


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
    {
        "category": "objective",
        "prompt": "Why add QA-SFT instead of only changing checkpoint selection?",
        "expected": "Checkpoint selection can pick a less bad checkpoint, but QA-SFT changes the training signal so the model is directly rewarded for answer tokens.",
    },
    {
        "category": "objective",
        "prompt": "What does answer-only QA-SFT mask out?",
        "expected": "It masks the question prefix and padding labels with -100 so supervised loss is computed only on answer tokens.",
    },
    {
        "category": "objective",
        "prompt": "Why can cached teacher distillation conflict with answer learning?",
        "expected": "Teacher KL can preserve the lambda 0 continuation distribution even when the supervised answer target wants a different completion.",
    },
    {
        "category": "objective",
        "prompt": "What is the purpose of context-only distillation?",
        "expected": "Context-only distillation keeps prompt behavior close to the continuous teacher while leaving answer tokens free for supervised learning.",
    },
    {
        "category": "objective",
        "prompt": "What mixed objective is being tested after QA-SFT?",
        "expected": "The mixed objective alternates document language-model batches with answer-supervised QA batches.",
    },
    {
        "category": "objective",
        "prompt": "Why keep document LM batches in the mixed objective?",
        "expected": "Document LM batches help preserve general next-token behavior while QA batches teach prompt-answer completion.",
    },
    {
        "category": "objective",
        "prompt": "What held-out metric is the current optimization target?",
        "expected": "The current target is held-out generation quality, measured with exact substring, token-overlap F1, and expected-token recall.",
    },
    {
        "category": "objective",
        "prompt": "What result would justify a longer Project N training run?",
        "expected": "A longer run is justified only after validation generation quality improves, not merely after training loss drops.",
    },
    {
        "category": "data",
        "prompt": "Why add more train QA rows to the corpus?",
        "expected": "More train QA rows give the supervised objective enough answer examples to test whether generation can recover without using held-out prompts.",
    },
    {
        "category": "data",
        "prompt": "Which prompt splits must stay held out from training?",
        "expected": "Validation prompts are used for checkpoint selection and test prompts are reserved for final generation quality checks.",
    },
    {
        "category": "data",
        "prompt": "Why should Project N avoid training on test prompts?",
        "expected": "Training on test prompts would leak the final generation gate and make the quality result untrustworthy.",
    },
    {
        "category": "data",
        "prompt": "What kind of corpus is qwen_eval_corpus_v1?",
        "expected": "It is a deterministic local engineering corpus built from Project N documents and curated prompt-answer rows.",
    },
    {
        "category": "data",
        "prompt": "Why is qwen_eval_corpus_v1 not a public benchmark?",
        "expected": "It is project-specific and small, so it is useful for engineering gates but not enough to claim broad model quality.",
    },
    {
        "category": "generation",
        "prompt": "What failure mode appeared in held-out Qwen generation?",
        "expected": "The compressed model often collapsed into repeated punctuation, repeated the tokens the or 1, or produced otherwise unusable completions.",
    },
    {
        "category": "generation",
        "prompt": "Why is exact substring rate not enough by itself?",
        "expected": "Exact substring is strict, so token-overlap F1 and expected-token recall also measure partial answer recovery.",
    },
    {
        "category": "generation",
        "prompt": "What does expected-token recall measure?",
        "expected": "Expected-token recall measures how much of the reference answer's token set appears in the generated answer.",
    },
    {
        "category": "generation",
        "prompt": "What does token-overlap F1 measure?",
        "expected": "Token-overlap F1 balances generated-token precision and expected-token recall using lexical token overlap.",
    },
    {
        "category": "generation",
        "prompt": "Why optimize against generation quality instead of only validation loss?",
        "expected": "Validation loss can recover while generated answers remain useless, so generation quality is the real user-facing gate.",
    },
    {
        "category": "generation",
        "prompt": "What should happen if generation collapse persists?",
        "expected": "If generation collapse persists, Project N should change the objective or data before spending time on longer runs.",
    },
    {
        "category": "distillation",
        "prompt": "What is online lambda-zero distillation?",
        "expected": "Online lambda-zero distillation temporarily evaluates the same model at lambda 0 each step and matches the lambda 1 logits to it.",
    },
    {
        "category": "distillation",
        "prompt": "What is cached lambda-zero distillation?",
        "expected": "Cached lambda-zero distillation records lambda 0 teacher logits before training and reuses them during lambda 1 recovery.",
    },
    {
        "category": "distillation",
        "prompt": "Why did Project N prefer cached lambda-zero distillation for the hybrid baseline?",
        "expected": "Cached lambda-zero distillation was faster, stable, and recovered the attention_gate hybrid better than the earlier broad target attempts.",
    },
    {
        "category": "distillation",
        "prompt": "What distillation weight was the attention_gate baseline using?",
        "expected": "The attention_gate baseline used cached lambda-zero teacher distillation with weight 2.",
    },
    {
        "category": "distillation",
        "prompt": "What does reducing distillation weight test?",
        "expected": "Reducing distillation weight tests whether teacher matching is overpowering the supervised answer objective.",
    },
    {
        "category": "architecture",
        "prompt": "What modules are compressed in the attention_gate target family?",
        "expected": "The attention_gate target family compresses q_proj, k_proj, v_proj, o_proj, and gate_proj.",
    },
    {
        "category": "architecture",
        "prompt": "Which modules are left full precision in the attention_gate baseline?",
        "expected": "The baseline leaves up_proj, down_proj, embeddings, normalization layers, and lm_head full precision.",
    },
    {
        "category": "architecture",
        "prompt": "Why leave up_proj and down_proj full precision for now?",
        "expected": "Prior ablations showed MLP compression was the hardest part, and leaving up_proj and down_proj full precision preserved more quality.",
    },
    {
        "category": "architecture",
        "prompt": "What did full ternary everything show?",
        "expected": "Full ternary everything showed too much quality loss for the current recovery recipe, so it is not the active baseline.",
    },
    {
        "category": "architecture",
        "prompt": "What is the current practical compression strategy?",
        "expected": "The practical strategy is hybrid compression: compress selected projection families and leave the most damaging parts full precision.",
    },
    {
        "category": "packing",
        "prompt": "Why prove projection-only pack and reload before adding E8 embeddings?",
        "expected": "Projection-only pack and reload isolates BitLinear serialization so embedding compression damage can be measured separately.",
    },
    {
        "category": "packing",
        "prompt": "What does pack/reload loss equivalence prove?",
        "expected": "It proves the saved packed artifact reloads with nearly the same measured loss as the in-memory compressed model.",
    },
    {
        "category": "packing",
        "prompt": "What does a small pack/reload loss delta mean?",
        "expected": "A small pack/reload loss delta means serialization and packed inference are not introducing a major extra regression.",
    },
    {
        "category": "e8",
        "prompt": "Why test E8 embedding compression separately?",
        "expected": "E8 embedding compression should be measured separately so its added loss can be distinguished from projection compression loss.",
    },
    {
        "category": "e8",
        "prompt": "What did the first E8 embedding proof measure?",
        "expected": "The first E8 proof measured the validation loss delta of projection plus E8 embeddings against projection-only packing.",
    },
    {
        "category": "vram",
        "prompt": "Why is the 6144 MB VRAM budget important?",
        "expected": "The 6144 MB budget represents a 6GB consumer GPU target, which is the practical constraint for Project N.",
    },
    {
        "category": "vram",
        "prompt": "Why does block cycling help with VRAM?",
        "expected": "Block cycling keeps optimizer state for only the active layer block instead of maintaining full optimizer state for all compressed layers.",
    },
    {
        "category": "vram",
        "prompt": "What does optimizer_state_entries report?",
        "expected": "optimizer_state_entries reports how many parameter states the block-cycling optimizer is currently holding.",
    },
    {
        "category": "validation",
        "prompt": "What does best-checkpoint restore do?",
        "expected": "Best-checkpoint restore saves the best evaluated BitLinear weights during training and restores them before final pack and reload.",
    },
    {
        "category": "validation",
        "prompt": "Why can generation checkpoint selection disagree with loss checkpoint selection?",
        "expected": "Generation scoring can prefer a checkpoint with slightly worse loss if its held-out prompt completions are better.",
    },
    {
        "category": "validation",
        "prompt": "What should be reported when an experiment fails to improve generation?",
        "expected": "A failed generation experiment should be reported plainly because it narrows the objective and data choices that are worth trying next.",
    },
    {
        "category": "release",
        "prompt": "Can Project N currently claim real-world model quality?",
        "expected": "No. It can claim promising compression mechanics under 6GB, but real-world model quality requires much stronger held-out generation results.",
    },
    {
        "category": "release",
        "prompt": "What has Project N already proven mechanically?",
        "expected": "Project N has mechanically proven Qwen layer surgery, hybrid BitLinear recovery, block-cycling VRAM control, and packed reload checks under the 6GB target.",
    },
    {
        "category": "release",
        "prompt": "What remains before claiming efficient real-world use?",
        "expected": "The project needs usable held-out generation, stronger domain data, longer validated training, and comparison against standard quantization baselines.",
    },
)

TRAIN_PROMPT_AUGMENTATION_TEMPLATES = (
    "In Project N, {prompt}",
    "Answer this Project N check: {prompt}",
    "For the compressed Qwen path, {prompt}",
    "State the current Project N answer: {prompt}",
    "Give the short engineering answer: {prompt}",
    "When reviewing Project N results, {prompt}",
    "For the 6GB Qwen compression work, {prompt}",
    "In the held-out generation gate, {prompt}",
)


# ---------------------------------------------------------------------------
# Natural QA records: varied topics, more realistic answers.
# All records go to train only (no leakage into val/test).
# ---------------------------------------------------------------------------

NATURAL_QA_RECORDS = (
    # Science
    {"category": "science", "prompt": "What does photosynthesis produce?",
     "expected": "Photosynthesis produces glucose and oxygen using sunlight, water, and carbon dioxide."},
    {"category": "science", "prompt": "What is the speed of light in a vacuum?",
     "expected": "The speed of light in a vacuum is approximately 299,792,458 metres per second."},
    {"category": "science", "prompt": "What is the chemical formula for water?",
     "expected": "The chemical formula for water is H2O."},
    {"category": "science", "prompt": "What force keeps planets in orbit around the Sun?",
     "expected": "Gravity keeps planets in orbit around the Sun."},
    {"category": "science", "prompt": "What is the powerhouse of the cell?",
     "expected": "The mitochondrion is the powerhouse of the cell because it produces ATP through cellular respiration."},
    {"category": "science", "prompt": "What are the three states of matter?",
     "expected": "The three common states of matter are solid, liquid, and gas."},
    {"category": "science", "prompt": "What element has the atomic number 1?",
     "expected": "Hydrogen has atomic number 1, making it the lightest and most abundant element."},
    # Math
    {"category": "math", "prompt": "What is 17 multiplied by 6?",
     "expected": "17 multiplied by 6 equals 102."},
    {"category": "math", "prompt": "What is the square root of 144?",
     "expected": "The square root of 144 is 12."},
    {"category": "math", "prompt": "How many degrees are in a right angle?",
     "expected": "A right angle has 90 degrees."},
    {"category": "math", "prompt": "What is the value of pi to two decimal places?",
     "expected": "Pi is approximately 3.14."},
    {"category": "math", "prompt": "What is 15 percent of 200?",
     "expected": "15 percent of 200 is 30."},
    {"category": "math", "prompt": "What is the formula for the area of a circle?",
     "expected": "The area of a circle is pi times the radius squared."},
    # Geography
    {"category": "geography", "prompt": "What is the capital of France?",
     "expected": "The capital of France is Paris."},
    {"category": "geography", "prompt": "What is the largest ocean on Earth?",
     "expected": "The Pacific Ocean is the largest ocean on Earth."},
    {"category": "geography", "prompt": "What is the longest river in the world?",
     "expected": "The Nile River in Africa is generally considered the longest river in the world."},
    {"category": "geography", "prompt": "On which continent is Brazil located?",
     "expected": "Brazil is located in South America."},
    {"category": "geography", "prompt": "What is the capital of Japan?",
     "expected": "The capital of Japan is Tokyo."},
    {"category": "geography", "prompt": "What mountain range separates Europe from Asia?",
     "expected": "The Ural Mountains traditionally mark the boundary separating Europe from Asia."},
    # History
    {"category": "history", "prompt": "In what year did the First World War end?",
     "expected": "The First World War ended in 1918."},
    {"category": "history", "prompt": "Who was the first person to walk on the Moon?",
     "expected": "Neil Armstrong was the first person to walk on the Moon, in July 1969."},
    {"category": "history", "prompt": "What empire built the Colosseum in Rome?",
     "expected": "The Roman Empire built the Colosseum, completing it around 80 AD."},
    {"category": "history", "prompt": "Which country launched the first artificial satellite?",
     "expected": "The Soviet Union launched Sputnik 1, the first artificial satellite, in 1957."},
    # Language
    {"category": "language", "prompt": "What is the opposite of the word 'ancient'?",
     "expected": "The opposite of ancient is modern or new."},
    {"category": "language", "prompt": "What part of speech is the word 'quickly'?",
     "expected": "The word quickly is an adverb because it modifies a verb."},
    {"category": "language", "prompt": "What is a synonym for the word 'happy'?",
     "expected": "Synonyms for happy include joyful, pleased, content, and cheerful."},
    # Common knowledge
    {"category": "common_knowledge", "prompt": "How many days are in a leap year?",
     "expected": "A leap year has 366 days."},
    {"category": "common_knowledge", "prompt": "What gas do humans breathe out?",
     "expected": "Humans breathe out carbon dioxide as a waste product of cellular respiration."},
    {"category": "common_knowledge", "prompt": "How many sides does a hexagon have?",
     "expected": "A hexagon has six sides."},
    {"category": "common_knowledge", "prompt": "What is the boiling point of water at sea level in Celsius?",
     "expected": "Water boils at 100 degrees Celsius at sea level."},
)

NATURAL_AUGMENTATION_TEMPLATES = (
    "Can you answer this: {prompt}",
    "Quick question: {prompt}",
    "Please tell me: {prompt}",
    "Answer briefly: {prompt}",
    "What is the answer to: {prompt}",
    "I would like to know: {prompt}",
    "Help me understand: {prompt}",
    "Give me the answer: {prompt}",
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
    if bucket < 3:
        return "train"
    if bucket == 3:
        return "validation"
    return "test"


def augmented_train_prompt_records(
    prompt_records: tuple[dict[str, str], ...] | list[dict[str, str]],
    *,
    augmentations_per_train_prompt: int,
) -> list[dict[str, object]]:
    if augmentations_per_train_prompt < 0:
        raise ValueError("augmentations_per_train_prompt must be >= 0.")
    if augmentations_per_train_prompt == 0:
        return []

    augmented: list[dict[str, object]] = []
    for prompt_idx, prompt_record in enumerate(prompt_records):
        if prompt_split_for_index(prompt_idx) != "train":
            continue
        for aug_idx in range(augmentations_per_train_prompt):
            template = TRAIN_PROMPT_AUGMENTATION_TEMPLATES[aug_idx % len(TRAIN_PROMPT_AUGMENTATION_TEMPLATES)]
            augmented.append(
                {
                    "base_prompt_idx": prompt_idx,
                    "augmentation_idx": aug_idx,
                    "category": prompt_record["category"],
                    "prompt": template.format(prompt=prompt_record["prompt"]),
                    "expected": prompt_record["expected"],
                }
            )
    return augmented


def augmented_natural_qa_records(
    natural_records: tuple[dict[str, str], ...] | list[dict[str, str]],
    *,
    augmentations_per_record: int = 4,
    val_count: int = 0,
    test_count: int = 0,
) -> list[dict[str, object]]:
    """Produce rows from NATURAL_QA_RECORDS.

    The first *val_count* records (before augmentation) go to the
    ``validation`` split and the next *test_count* records go to the ``test``
    split so we have held-out domain-general generation signals. The remaining
    records get a base row plus up to
    *augmentations_per_record* train rows each.

    Validation and test rows are never augmented.
    """
    if augmentations_per_record < 0:
        raise ValueError("augmentations_per_record must be >= 0.")
    if val_count < 0:
        raise ValueError("val_count must be >= 0.")
    if test_count < 0:
        raise ValueError("test_count must be >= 0.")
    if augmentations_per_record == 0 and val_count == 0 and test_count == 0:
        return []
    result: list[dict[str, object]] = []
    for rec_idx, rec in enumerate(natural_records):
        if rec_idx < val_count:
            split = "validation"
        elif rec_idx < val_count + test_count:
            split = "test"
        else:
            split = "train"
        result.append({
            "id": f"nat-{rec_idx:04d}-{_slug(rec['category'])}",
            "split": split,
            "category": rec["category"],
            "prompt": rec["prompt"],
            "expected": rec["expected"],
        })
        if split != "train":
            # Held-out rows are never augmented.
            continue
        for aug_idx in range(min(augmentations_per_record, len(NATURAL_AUGMENTATION_TEMPLATES))):
            template = NATURAL_AUGMENTATION_TEMPLATES[aug_idx % len(NATURAL_AUGMENTATION_TEMPLATES)]
            result.append({
                "id": f"nat-aug-{rec_idx:04d}-{aug_idx:02d}-{_slug(rec['category'])}",
                "split": "train",
                "category": rec["category"],
                "prompt": template.format(prompt=rec["prompt"]),
                "expected": rec["expected"],
                "base_natural_idx": rec_idx,
            })
    return result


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
    train_prompt_augmentations: int = 8,
    target_words: int = 72,
    stride_words: int = 48,
    include_natural_qa: bool = False,
    natural_qa_augmentations: int = 4,
    natural_qa_val_count: int = 0,
    natural_qa_test_count: int = 0,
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
    for aug_record in augmented_train_prompt_records(
        prompt_records,
        augmentations_per_train_prompt=train_prompt_augmentations,
    ):
        records.append(
            {
                "id": (
                    f"qa-aug-{int(aug_record['base_prompt_idx']):04d}-"
                    f"{int(aug_record['augmentation_idx']):02d}-"
                    f"{_slug(str(aug_record['category']))}"
                ),
                "split": "train",
                "category": aug_record["category"],
                "prompt": aug_record["prompt"],
                "expected": aug_record["expected"],
                "base_prompt_idx": aug_record["base_prompt_idx"],
            }
        )

    if include_natural_qa:
        for nat_record in augmented_natural_qa_records(
            NATURAL_QA_RECORDS,
            augmentations_per_record=natural_qa_augmentations,
            val_count=natural_qa_val_count,
            test_count=natural_qa_test_count,
        ):
            records.append(nat_record)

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
    parser.add_argument("--out", default="benchmarks/qwen_eval_corpus_v4.jsonl")
    parser.add_argument("--min-records", type=int, default=120)
    parser.add_argument("--target-words", type=int, default=72)
    parser.add_argument("--stride-words", type=int, default=48)
    parser.add_argument("--train-prompt-augmentations", type=int, default=8)
    parser.add_argument(
        "--include-natural-qa",
        action="store_true",
        default=True,
        help="Include natural QA records (science, math, geography, etc.) in the corpus (default: True).",
    )
    parser.add_argument(
        "--no-natural-qa",
        dest="include_natural_qa",
        action="store_false",
        help="Exclude natural QA records.",
    )
    parser.add_argument(
        "--natural-qa-augmentations",
        type=int,
        default=4,
        help="Number of phrasing augmentations per natural QA record (default: 4).",
    )
    parser.add_argument(
        "--natural-qa-val-count",
        type=int,
        default=0,
        dest="natural_qa_val_count",
        help=(
            "Number of natural QA records (before augmentation) to assign to the "
            "validation split instead of train (default: 0). "
            "Use 8-10 to get a held-out domain-general generation signal. "
            "Validation rows are never augmented."
        ),
    )
    parser.add_argument(
        "--natural-qa-test-count",
        type=int,
        default=0,
        dest="natural_qa_test_count",
        help=(
            "Number of natural QA records after the validation holdout to assign "
            "to the test split instead of train (default: 0). Test rows are never "
            "augmented."
        ),
    )
    parser.add_argument(
        "--include-heldout-natural-qa",
        nargs=0,
        action=_HeldoutNaturalQaAction,
        help=(
            "Compatibility alias for --include-natural-qa --natural-qa-val-count 8. "
            "Use --natural-qa-val-count for explicit counts."
        ),
    )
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
        train_prompt_augmentations=args.train_prompt_augmentations,
        include_natural_qa=args.include_natural_qa,
        natural_qa_augmentations=args.natural_qa_augmentations,
        natural_qa_val_count=args.natural_qa_val_count,
        natural_qa_test_count=args.natural_qa_test_count,
    )
    assert_min_records(records, minimum=args.min_records)
    write_jsonl(records, out_path)
    splits = {split: sum(1 for row in records if row["split"] == split) for split in ("train", "validation", "test")}
    print(f"Wrote {len(records)} records to {out_path}")
    print(f"Splits: {splits}")


if __name__ == "__main__":
    main()
