"""
Qwen3-0.6B VRAM accounting and tiny block-cycling training smoke.

The default modes verify the next engineering gate: load the real Qwen
checkpoint, swap the target projections to BitLinear, freeze non-BitLinear
parameters, collect one optimizer block per decoder layer, initialize
BlockCyclingOptimizer, and optionally run a tiny forward/backward smoke under a
VRAM budget. The quality-smoke mode adds a deliberately tiny real-text check:
compare lambda=0 reference loss, zero-shot ternary loss, and short ramp-training
loss on local text chunks.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from neuro_symbolic import (
    BitLinear,
    BlockCyclingOptimizer,
    QWEN3_BITLINEAR_TARGETS,
    collect_bitlinear_layer_blocks,
    register_block_cycling_hooks,
    set_bitlinear_lambda,
    swap_linear_to_bitlinear,
)


MODEL_NAME = "Qwen/Qwen3-0.6B"
VRAM_BUDGET_MB = 6144.0
SUPPORTED_SCHEDULES = (
    "linear",
    "cosine",
    "hold-low-then-ramp",
    "ramp-then-hold",
    "full-ternary",
    "two-stage",
)
SUPPORTED_SCALING_MODES = ("mean", "median", "row-mean", "row-median")
SUPPORTED_DISTILL_TEACHER_MODES = ("online", "cached-lambda0")
SUPPORTED_DISTILL_TOKEN_MODES = ("all", "context", "supervised")
VALID_CORPUS_SPLITS = ("train", "validation", "test")
CHECKPOINT_SELECTION_MODES = ("auto", "recovery", "generation")
TRAIN_OBJECTIVES = ("lm", "qa-sft", "mixed-lm-qa-sft")
ATTENTION_TARGETS = ("k_proj", "o_proj", "q_proj", "v_proj")
MLP_TARGETS = ("down_proj", "gate_proj", "up_proj")
TARGET_FAMILIES = {
    "all": tuple(sorted(QWEN3_BITLINEAR_TARGETS)),
    "attention": ATTENTION_TARGETS,
    "mlp": MLP_TARGETS,
    "qkv": ("k_proj", "q_proj", "v_proj"),
    "output": ("o_proj",),
    "gate": ("gate_proj",),
    "up": ("up_proj",),
    "down": ("down_proj",),
    # intermediate families between qkv and full attention_gate
    "qkv_output": tuple(sorted(("k_proj", "q_proj", "v_proj", "o_proj"))),
    "qkv_gate": tuple(sorted(("k_proj", "q_proj", "v_proj", "gate_proj"))),
    # full combinations
    "attention_gate": tuple(sorted((*ATTENTION_TARGETS, "gate_proj"))),
    "attention_up": tuple(sorted((*ATTENTION_TARGETS, "up_proj"))),
    "attention_down": tuple(sorted((*ATTENTION_TARGETS, "down_proj"))),
    "attention_gate_up": tuple(sorted((*ATTENTION_TARGETS, "gate_proj", "up_proj"))),
    "attention_gate_down": tuple(sorted((*ATTENTION_TARGETS, "gate_proj", "down_proj"))),
    "attention_up_down": tuple(sorted((*ATTENTION_TARGETS, "up_proj", "down_proj"))),
}


DEFAULT_QUALITY_TEXTS = [
    "Project N studies whether ternary BitLinear weights can make language model fine tuning fit on consumer GPUs.",
    "The experiment keeps embeddings and the language modeling head in full precision while projection matrices are compressed.",
    "Block cycling trains one transformer layer at a time and evicts optimizer momentum state when the active layer changes.",
    "The quality gate compares continuous weights, zero shot ternary weights, and a very short real text training run.",
    "A useful smoke test should report honest losses even when a tiny run does not recover model quality.",
    "The goal is not to prove convergence in one minute, but to catch broken gradients, memory spikes, and impossible baselines.",
]


@dataclass
class QwenBlockCyclingSetup:
    swapped_modules: int
    blocks: list[list[nn.Parameter]]
    optimizer: BlockCyclingOptimizer
    total_parameters: int
    trainable_parameters: int
    trainable_parameter_tensors: int

    def summary(self) -> dict[str, int]:
        return {
            "swapped_modules": self.swapped_modules,
            "blocks": len(self.blocks),
            "total_parameters": self.total_parameters,
            "trainable_parameters": self.trainable_parameters,
            "trainable_parameter_tensors": self.trainable_parameter_tensors,
        }


def freeze_non_bitlinear(model: nn.Module) -> None:
    """Freeze the base model and leave only BitLinear-local params trainable."""
    for param in model.parameters():
        param.requires_grad = False

    for module in model.modules():
        if isinstance(module, BitLinear):
            for param in module.parameters(recurse=False):
                param.requires_grad = True


def target_modules_for_family(family: str) -> tuple[str, ...]:
    try:
        return TARGET_FAMILIES[family]
    except KeyError as exc:
        raise ValueError(f"Unsupported target family {family!r}; choose one of {tuple(TARGET_FAMILIES)}.") from exc


def prepare_qwen_for_block_cycling(
    model: nn.Module,
    *,
    use_checkpoint: bool = True,
    lambda_value: float = 0.0,
    lr: float = 1e-3,
    inactive_lr: float = 1e-5,
    target_modules=QWEN3_BITLINEAR_TARGETS,
    scaling_mode: str = "mean",
    exclude_start_layers: int = 0,
    exclude_end_layers: int = 0,
) -> QwenBlockCyclingSetup:
    """Prepare a Qwen/Llama-shaped model for one-block-at-a-time training."""
    swapped = swap_linear_to_bitlinear(
        model,
        target_modules=target_modules,
        use_checkpoint=use_checkpoint,
        scaling_mode=scaling_mode,
        exclude_start_layers=exclude_start_layers,
        exclude_end_layers=exclude_end_layers,
    )
    freeze_non_bitlinear(model)
    set_bitlinear_lambda(model, lambda_value)

    blocks = collect_bitlinear_layer_blocks(model)
    if not blocks:
        raise ValueError("No BitLinear decoder-layer blocks were found after Qwen surgery.")

    optimizer = BlockCyclingOptimizer(blocks, lr=lr, inactive_lr=inactive_lr, update_type="signSGD")
    optimizer.set_active_block(0)

    return QwenBlockCyclingSetup(
        swapped_modules=swapped,
        blocks=blocks,
        optimizer=optimizer,
        total_parameters=sum(param.numel() for param in model.parameters()),
        trainable_parameters=sum(param.numel() for param in model.parameters() if param.requires_grad),
        trainable_parameter_tensors=sum(1 for param in model.parameters() if param.requires_grad),
    )


def resolve_dtype(name: str) -> torch.dtype:
    if name == "float32":
        return torch.float32
    if name == "float16":
        return torch.float16
    if name == "bfloat16":
        return torch.bfloat16
    raise ValueError(f"Unsupported dtype: {name}")


def cuda_memory_snapshot(device: torch.device) -> dict[str, float]:
    if device.type != "cuda":
        return {
            "allocated_mb": 0.0,
            "reserved_mb": 0.0,
            "peak_allocated_mb": 0.0,
            "peak_reserved_mb": 0.0,
        }

    torch.cuda.synchronize(device)
    return {
        "allocated_mb": torch.cuda.memory_allocated(device) / (1024 * 1024),
        "reserved_mb": torch.cuda.memory_reserved(device) / (1024 * 1024),
        "peak_allocated_mb": torch.cuda.max_memory_allocated(device) / (1024 * 1024),
        "peak_reserved_mb": torch.cuda.max_memory_reserved(device) / (1024 * 1024),
    }


def load_qwen_model(model_name: str, dtype: torch.dtype, device: torch.device) -> nn.Module:
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)


def make_random_batch(model: nn.Module, batch_size: int, seq_len: int, device: torch.device, seed: int) -> torch.Tensor:
    vocab_size = int(model.config.vocab_size)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randint(0, vocab_size, (batch_size, seq_len), generator=generator, device=device)


def load_quality_texts(path: str | None) -> list[str]:
    if path is None:
        return DEFAULT_QUALITY_TEXTS

    text = Path(path).read_text(encoding="utf-8")
    chunks = [line.strip() for line in text.splitlines() if line.strip()]
    return chunks if chunks else [text]


def load_eval_corpus(path: str | Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    corpus_path = Path(path)
    for line_number, line in enumerate(corpus_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSONL at {corpus_path}:{line_number}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"Corpus row {line_number} must be a JSON object.")
        split = str(row.get("split", "")).strip()
        if split not in VALID_CORPUS_SPLITS:
            raise ValueError(
                f"Unsupported corpus split {split!r} on row {line_number}; "
                f"expected one of {VALID_CORPUS_SPLITS}."
            )
        corpus_record_text(row, line_number=line_number)
        rows.append(row)
    if not rows:
        raise ValueError(f"Corpus {corpus_path} did not contain any records.")
    return rows


def corpus_record_text(row: dict[str, object], *, line_number: int | None = None) -> str:
    text = row.get("text")
    if isinstance(text, str) and text.strip():
        return text.strip()
    prompt = row.get("prompt")
    expected = row.get("expected")
    if isinstance(prompt, str) and prompt.strip() and isinstance(expected, str) and expected.strip():
        return f"{prompt.strip()}\n{expected.strip()}"
    location = f" on row {line_number}" if line_number is not None else ""
    raise ValueError(f"Corpus record{location} must provide non-empty text or prompt+expected fields.")


def corpus_texts_for_split(rows: list[dict[str, object]], split: str) -> list[str]:
    texts = [corpus_record_text(row) for row in rows if row.get("split") == split]
    if not texts:
        raise ValueError(f"Corpus does not contain any records for split {split!r}.")
    return texts


def corpus_prompt_records(rows: list[dict[str, object]], split: str) -> list[dict[str, object]]:
    records = [
        row
        for row in rows
        if row.get("split") == split
        and isinstance(row.get("prompt"), str)
        and str(row.get("prompt")).strip()
        and isinstance(row.get("expected"), str)
        and str(row.get("expected")).strip()
    ]
    if not records:
        raise ValueError(f"Corpus split {split!r} does not contain any prompt+expected records.")
    return records


def build_text_batches(tokenizer, texts: list[str], seq_len: int, max_batches: int, device: torch.device) -> torch.Tensor:
    token_ids: list[int] = []
    target_tokens = seq_len * max_batches
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded["input_ids"])
        if len(token_ids) >= target_tokens:
            break

    if len(token_ids) < target_tokens:
        raise ValueError(
            f"Not enough tokenized text for {max_batches} batches of seq_len={seq_len}: "
            f"got {len(token_ids)} tokens, need {target_tokens}."
        )

    return torch.tensor(token_ids[:target_tokens], dtype=torch.long, device=device).view(max_batches, seq_len)


def build_cycled_text_batches(tokenizer, texts: list[str], seq_len: int, max_batches: int, device: torch.device) -> torch.Tensor:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    if max_batches < 1:
        raise ValueError("max_batches must be >= 1.")

    token_ids: list[int] = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded["input_ids"])
    if not token_ids:
        raise ValueError("Mixed LM training requires at least one tokenized text token.")

    target_tokens = seq_len * max_batches
    repeated = list(token_ids)
    while len(repeated) < target_tokens:
        repeated.extend(token_ids)
    return torch.tensor(repeated[:target_tokens], dtype=torch.long, device=device).view(max_batches, seq_len)


def build_lm_training_batches(tokenizer, texts: list[str], seq_len: int, max_batches: int, device: torch.device) -> dict[str, torch.Tensor]:
    input_ids = build_cycled_text_batches(tokenizer, texts, seq_len, max_batches, device)
    return {
        "input_ids": input_ids,
        "labels": input_ids.clone(),
        "distill_context_mask": torch.ones_like(input_ids, dtype=torch.bool),
    }


def qa_sft_text(prompt: str, expected: str) -> tuple[str, str]:
    prefix = f"Question: {prompt.strip()}\nAnswer: "
    return prefix, f"{prefix}{expected.strip()}"


def build_qa_sft_batches(
    tokenizer,
    records: list[dict[str, object]],
    seq_len: int,
    max_batches: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    if max_batches < 1:
        raise ValueError("max_batches must be >= 1.")
    if not records:
        raise ValueError("QA-SFT training requires at least one prompt+expected record.")

    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if pad_token_id is None:
        pad_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = 0
    eos_token_id = getattr(tokenizer, "eos_token_id", None)

    input_rows: list[list[int]] = []
    label_rows: list[list[int]] = []
    context_mask_rows: list[list[bool]] = []
    record_idx = 0
    attempts = 0
    max_attempts = max_batches * max(4, len(records) * 2)
    while len(input_rows) < max_batches and attempts < max_attempts:
        record = records[record_idx % len(records)]
        record_idx += 1
        attempts += 1
        prefix, full_text = qa_sft_text(str(record["prompt"]), str(record["expected"]))
        prefix_ids = [int(token_id) for token_id in tokenizer(prefix, add_special_tokens=False)["input_ids"]]
        full_ids = [int(token_id) for token_id in tokenizer(full_text, add_special_tokens=False)["input_ids"]]
        if eos_token_id is not None:
            full_ids.append(int(eos_token_id))

        input_ids = full_ids[:seq_len]
        labels = list(input_ids)
        prompt_tokens = min(len(prefix_ids), len(labels))
        context_mask = [False] * len(input_ids)
        for label_idx in range(prompt_tokens):
            labels[label_idx] = -100
            context_mask[label_idx] = True
        if all(label == -100 for label in labels):
            continue
        while len(input_ids) < seq_len:
            input_ids.append(int(pad_token_id))
            labels.append(-100)
            context_mask.append(False)
        input_rows.append(input_ids)
        label_rows.append(labels)
        context_mask_rows.append(context_mask)

    if len(input_rows) < max_batches:
        raise ValueError(
            f"Not enough QA-SFT records with answer tokens inside seq_len={seq_len}: "
            f"built {len(input_rows)} rows, need {max_batches}."
        )

    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long, device=device),
        "labels": torch.tensor(label_rows, dtype=torch.long, device=device),
        "distill_context_mask": torch.tensor(context_mask_rows, dtype=torch.bool, device=device),
    }


def build_mixed_lm_qa_sft_batches(
    tokenizer,
    texts: list[str],
    records: list[dict[str, object]],
    seq_len: int,
    max_batches: int,
    qa_ratio: float,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    if not 0.0 < qa_ratio < 1.0:
        raise ValueError("qa_ratio must be greater than 0 and less than 1 for mixed-lm-qa-sft.")
    if max_batches < 2:
        raise ValueError("mixed-lm-qa-sft requires at least two training batches.")

    qa_batches = max(1, min(max_batches - 1, math.ceil(max_batches * qa_ratio)))
    lm_batches = max_batches - qa_batches
    qa_pool = build_qa_sft_batches(tokenizer, records, seq_len, qa_batches, device)
    lm_pool = build_lm_training_batches(tokenizer, texts, seq_len, lm_batches, device)

    rows: dict[str, list[torch.Tensor]] = {"input_ids": [], "labels": [], "distill_context_mask": []}
    qa_used = 0
    lm_used = 0
    for slot in range(max_batches):
        target_qa_seen = min(qa_batches, math.ceil((slot + 1) * qa_ratio))
        use_qa = qa_used < target_qa_seen or lm_used >= lm_batches
        pool = qa_pool if use_qa else lm_pool
        row_idx = qa_used if use_qa else lm_used
        for key in rows:
            rows[key].append(pool[key][row_idx])
        if use_qa:
            qa_used += 1
        else:
            lm_used += 1

    return {key: torch.stack(value, dim=0) for key, value in rows.items()}


def build_strided_text_batches(
    tokenizer,
    texts: list[str],
    seq_len: int,
    max_batches: int,
    device: torch.device,
    *,
    start_window: int,
    window_stride: int,
) -> torch.Tensor:
    if seq_len < 1:
        raise ValueError("seq_len must be >= 1.")
    if max_batches < 1:
        raise ValueError("max_batches must be >= 1.")
    if start_window < 0:
        raise ValueError("start_window must be >= 0.")
    if window_stride < 1:
        raise ValueError("window_stride must be >= 1.")

    last_window = start_window + window_stride * (max_batches - 1)
    target_tokens = seq_len * (last_window + 1)
    token_ids: list[int] = []
    for text in texts:
        encoded = tokenizer(text, add_special_tokens=False)
        token_ids.extend(int(token_id) for token_id in encoded["input_ids"])
        if len(token_ids) >= target_tokens:
            break

    if len(token_ids) < target_tokens:
        raise ValueError(
            f"Not enough tokenized text for {max_batches} strided batches of seq_len={seq_len}, "
            f"start_window={start_window}, window_stride={window_stride}: "
            f"got {len(token_ids)} tokens, need {target_tokens}."
        )

    rows = []
    for batch_idx in range(max_batches):
        window = start_window + batch_idx * window_stride
        offset = window * seq_len
        rows.append(token_ids[offset : offset + seq_len])
    return torch.tensor(rows, dtype=torch.long, device=device)


def lambda_schedule(step: int, steps: int, start: float, end: float, schedule: str = "linear") -> float:
    if steps <= 1:
        return end
    if schedule not in SUPPORTED_SCHEDULES:
        raise ValueError(f"Unsupported schedule {schedule!r}; choose one of {SUPPORTED_SCHEDULES}.")

    frac = step / (steps - 1)
    if schedule == "full-ternary":
        return end
    if schedule == "cosine":
        frac = 0.5 * (1.0 - math.cos(math.pi * frac))
    elif schedule == "hold-low-then-ramp":
        hold_until = steps // 2
        if step <= hold_until:
            return start
        frac = (step - hold_until) / max(1, steps - 1 - hold_until)
    elif schedule == "ramp-then-hold":
        ramp_until = max(1, (steps - 1) // 2)
        if step >= ramp_until:
            return end
        frac = step / ramp_until
    elif schedule == "two-stage":
        if step == 0:
            return start
        if frac < 1 / 3:
            frac = 0.25
        elif frac < 2 / 3:
            frac = 0.5
        else:
            frac = 1.0
    return start + (end - start) * frac


def select_cyclic_batch(batches: torch.Tensor, step: int, batch_size: int) -> tuple[torch.Tensor, list[int]]:
    if batches.dim() == 1:
        batches = batches.unsqueeze(0)
    if batches.size(0) == 0:
        raise ValueError("Cannot select from an empty batch pool.")
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    start_idx = (step * batch_size) % batches.size(0)
    indices = [(start_idx + offset) % batches.size(0) for offset in range(batch_size)]
    index_tensor = torch.tensor(indices, dtype=torch.long, device=batches.device)
    return batches.index_select(0, index_tensor), indices


def training_pool_input_ids(batch_pool) -> torch.Tensor:
    if isinstance(batch_pool, dict):
        return batch_pool["input_ids"]
    return batch_pool


def select_training_batch_payload(batch_pool, step: int, batch_size: int) -> dict[str, object]:
    input_pool = training_pool_input_ids(batch_pool)
    input_ids, indices = select_cyclic_batch(input_pool, step, batch_size)
    payload: dict[str, object] = {"input_ids": input_ids, "indices": indices}
    if isinstance(batch_pool, dict):
        labels_pool = batch_pool.get("labels")
        if labels_pool is None:
            labels = input_ids
        else:
            index_tensor = torch.tensor(indices, dtype=torch.long, device=labels_pool.device)
            labels = labels_pool.index_select(0, index_tensor)
        for key, value in batch_pool.items():
            if key in {"input_ids", "labels"} or not torch.is_tensor(value):
                continue
            if value.shape[:1] == input_pool.shape[:1]:
                index_tensor = torch.tensor(indices, dtype=torch.long, device=value.device)
                payload[key] = value.index_select(0, index_tensor)
    else:
        labels = input_ids
    payload["labels"] = labels
    return payload


def select_cyclic_training_batch(batch_pool, step: int, batch_size: int) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    payload = select_training_batch_payload(batch_pool, step, batch_size)
    return payload["input_ids"], payload["labels"], payload["indices"]


@torch.no_grad()
def evaluate_text_loss(model: nn.Module, batches: torch.Tensor) -> dict[str, float]:
    model.eval()
    losses: list[float] = []
    total_tokens = 0
    weighted_loss = 0.0

    for row in batches:
        input_ids = row.unsqueeze(0)
        out = model(input_ids=input_ids, labels=input_ids)
        loss = float(out.loss.detach().cpu())
        losses.append(loss)
        tokens = int(input_ids.numel())
        weighted_loss += loss * tokens
        total_tokens += tokens

    mean_loss = weighted_loss / max(1, total_tokens)
    return {
        "loss": mean_loss,
        "perplexity": float(torch.exp(torch.tensor(mean_loss)).item()),
        "batches": len(losses),
        "tokens": total_tokens,
    }


_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_TOKEN_ALIASES = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
}


def _raw_text_tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _score_tokens(text: str) -> list[str]:
    tokens: list[str] = []
    for token in _raw_text_tokens(text):
        pieces = token.split("_")
        tokens.extend(_TOKEN_ALIASES.get(piece, piece) for piece in pieces if piece)
    return tokens


def _normalized_substring_text(text: str) -> str:
    return " ".join(_raw_text_tokens(text))


_SENTENCE_TRANSFORMER_MODEL = None

def _get_semantic_similarity(generated: str, expected: str) -> float:
    global _SENTENCE_TRANSFORMER_MODEL
    try:
        from sentence_transformers import SentenceTransformer
        import torch.nn.functional as F
        if _SENTENCE_TRANSFORMER_MODEL is None:
            _SENTENCE_TRANSFORMER_MODEL = SentenceTransformer("all-MiniLM-L6-v2")
        
        # Disable tokenizers parallelism warning
        import os
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        
        embeddings = _SENTENCE_TRANSFORMER_MODEL.encode([generated, expected], convert_to_tensor=True)
        sim = F.cosine_similarity(embeddings[0].unsqueeze(0), embeddings[1].unsqueeze(0))
        return float(sim.item())
    except Exception:
        return 0.0

def _calculate_ngram_repetition(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    unique_ngrams = set(ngrams)
    return 1.0 - (len(unique_ngrams) / len(ngrams))


def score_generation_text(generated: str, expected: str) -> dict[str, object]:
    generated_tokens = _score_tokens(generated)
    expected_tokens = _score_tokens(expected)
    generated_counts: dict[str, int] = {}
    for token in generated_tokens:
        generated_counts[token] = generated_counts.get(token, 0) + 1

    overlap = 0
    for token in expected_tokens:
        count = generated_counts.get(token, 0)
        if count > 0:
            overlap += 1
            generated_counts[token] = count - 1

    precision = overlap / len(generated_tokens) if generated_tokens else 0.0
    recall = overlap / len(expected_tokens) if expected_tokens else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    expected_substring = _normalized_substring_text(expected)
    generated_substring = _normalized_substring_text(generated)
    
    # Calculate additional metrics
    rep_2g = _calculate_ngram_repetition(generated_tokens, 2)
    rep_3g = _calculate_ngram_repetition(generated_tokens, 3)
    sem_sim = _get_semantic_similarity(generated, expected)
    
    return {
        "exact_substring": bool(expected_substring and expected_substring in generated_substring),
        "token_overlap_f1": f1,
        "expected_token_recall": recall,
        "generated_tokens": len(_raw_text_tokens(generated)),
        "expected_tokens": len(_raw_text_tokens(expected)),
        "overlap_tokens": overlap,
        "repetition_2gram_rate": rep_2g,
        "repetition_3gram_rate": rep_3g,
        "semantic_similarity": sem_sim,
    }


@torch.no_grad()
def generate_completion_text(
    model: nn.Module,
    tokenizer,
    prompt: str,
    device: torch.device,
    *,
    max_new_tokens: int,
) -> str:
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask")
    if attention_mask is not None:
        attention_mask = attention_mask.to(device)
    pad_token_id = getattr(tokenizer, "pad_token_id", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if pad_token_id is None:
        pad_token_id = eos_token_id
    generated = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=pad_token_id,
        eos_token_id=eos_token_id,
    )
    completion_ids = generated[0, input_ids.shape[1] :]
    return tokenizer.decode(completion_ids, skip_special_tokens=True).strip()


def evaluate_generation_quality(
    model: nn.Module,
    tokenizer,
    records: list[dict[str, object]],
    device: torch.device,
    *,
    max_records: int,
    max_new_tokens: int,
) -> dict[str, object]:
    selected = records[:max_records] if max_records > 0 else []
    rows = []
    for record in selected:
        prompt = str(record["prompt"])
        expected = str(record["expected"])
        completion = generate_completion_text(
            model,
            tokenizer,
            prompt,
            device,
            max_new_tokens=max_new_tokens,
        )
        rows.append({
            "id": record.get("id"),
            "category": record.get("category"),
            "prompt": prompt,
            "expected": expected,
            "generated": completion,
            "score": score_generation_text(completion, expected),
        })

    count = len(rows)
    if count == 0:
        return {
            "count": 0,
            "exact_substring_rate": 0.0,
            "avg_token_overlap_f1": 0.0,
            "avg_expected_token_recall": 0.0,
            "avg_repetition_2gram_rate": 0.0,
            "avg_repetition_3gram_rate": 0.0,
            "avg_semantic_similarity": 0.0,
            "records": [],
        }
    exact = sum(1 for row in rows if row["score"]["exact_substring"])
    avg_f1 = sum(float(row["score"]["token_overlap_f1"]) for row in rows) / count
    avg_recall = sum(float(row["score"]["expected_token_recall"]) for row in rows) / count
    avg_rep_2g = sum(float(row["score"].get("repetition_2gram_rate", 0.0)) for row in rows) / count
    avg_rep_3g = sum(float(row["score"].get("repetition_3gram_rate", 0.0)) for row in rows) / count
    avg_sem_sim = sum(float(row["score"].get("semantic_similarity", 0.0)) for row in rows) / count
    return {
        "count": count,
        "exact_substring_rate": exact / count,
        "avg_token_overlap_f1": avg_f1,
        "avg_expected_token_recall": avg_recall,
        "avg_repetition_2gram_rate": avg_rep_2g,
        "avg_repetition_3gram_rate": avg_rep_3g,
        "avg_semantic_similarity": avg_sem_sim,
        "records": rows,
    }


def generation_quality_selection_score(generation_quality: dict[str, object] | None) -> float:
    if not generation_quality:
        return float("-inf")
    return (
        float(generation_quality.get("avg_expected_token_recall", 0.0))
        + float(generation_quality.get("avg_token_overlap_f1", 0.0))
        + float(generation_quality.get("exact_substring_rate", 0.0))
    )


def evaluate_lambda_curve(
    model: nn.Module,
    batches: torch.Tensor,
    lambdas: list[float],
    reference_loss: float,
    zero_shot_loss: float,
) -> list[dict[str, object]]:
    curve = []
    for lambda_value in lambdas:
        set_bitlinear_lambda(model, lambda_value)
        metrics = evaluate_text_loss(model, batches)
        quality = quality_gate_summary(reference_loss, zero_shot_loss, metrics["loss"])
        curve.append({"lambda": lambda_value, **metrics, **quality})
    return curve


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    *,
    temperature: float,
    token_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if temperature <= 0:
        raise ValueError("distillation temperature must be positive.")
    student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
    teacher_probs = F.softmax(teacher_logits.detach() / temperature, dim=-1)
    per_token_kl = F.kl_div(student_log_probs, teacher_probs, reduction="none").sum(dim=-1)
    if token_mask is not None:
        token_mask = token_mask.to(device=per_token_kl.device, dtype=torch.bool)
        if token_mask.shape != per_token_kl.shape:
            raise ValueError(f"token_mask shape {tuple(token_mask.shape)} does not match KL shape {tuple(per_token_kl.shape)}.")
        if not token_mask.any():
            return per_token_kl.new_zeros(())
        per_token_kl = per_token_kl.masked_select(token_mask)
    return per_token_kl.mean() * (temperature**2)


def distillation_token_mask(payload: dict[str, object], mode: str) -> torch.Tensor | None:
    if mode == "all":
        return None
    if mode == "context":
        mask = payload.get("distill_context_mask")
        if torch.is_tensor(mask):
            return mask
        return torch.ones_like(payload["input_ids"], dtype=torch.bool)
    if mode == "supervised":
        labels = payload["labels"]
        if not torch.is_tensor(labels):
            raise ValueError("Training payload labels must be a tensor.")
        return labels != -100
    raise ValueError(f"Unsupported distill_token_mode {mode!r}.")


def build_lambda0_teacher_cache(model: nn.Module, batch_pool: torch.Tensor) -> torch.Tensor:
    """Capture a frozen lambda=0 teacher logit tensor for each training row."""
    was_training = model.training
    set_bitlinear_lambda(model, 0.0)
    model.eval()
    cached_rows = []
    input_pool = training_pool_input_ids(batch_pool)
    with torch.no_grad():
        for row in input_pool:
            cached_rows.append(model(input_ids=row.unsqueeze(0)).logits.detach().cpu())
    if was_training:
        model.train()
    return torch.cat(cached_rows, dim=0)


def select_cached_teacher_logits(cache: torch.Tensor, batch_indices: list[int], device: torch.device) -> torch.Tensor:
    index = torch.tensor(batch_indices, dtype=torch.long)
    return cache.index_select(0, index).to(device=device)


def capture_bitlinear_weights(model: nn.Module) -> list[dict[str, torch.Tensor | None]]:
    snapshots = []
    for module in model.modules():
        if isinstance(module, BitLinear):
            snapshots.append(
                {
                    "weight": module.weight.detach().cpu().clone(),
                    "bias": module.bias.detach().cpu().clone() if module.bias is not None else None,
                }
            )
    return snapshots


def restore_bitlinear_weights(model: nn.Module, snapshot: list[dict[str, torch.Tensor | None]]) -> None:
    modules = [module for module in model.modules() if isinstance(module, BitLinear)]
    if len(modules) != len(snapshot):
        raise ValueError(f"Snapshot has {len(snapshot)} BitLinear weights, but model has {len(modules)}.")
    with torch.no_grad():
        for module, state in zip(modules, snapshot):
            weight = state["weight"]
            if weight is None:
                raise ValueError("BitLinear checkpoint is missing a weight tensor.")
            module.weight.copy_(weight.to(device=module.weight.device, dtype=module.weight.dtype))
            bias = state["bias"]
            if module.bias is not None:
                if bias is None:
                    raise ValueError("BitLinear checkpoint is missing a bias tensor.")
                module.bias.copy_(bias.to(device=module.bias.device, dtype=module.bias.dtype))


def choose_better_eval_checkpoint(
    current: dict[str, object] | None,
    candidate: dict[str, object],
    *,
    selection_metric: str = "recovery",
) -> dict[str, object]:
    if current is None:
        return candidate
    if selection_metric not in CHECKPOINT_SELECTION_MODES:
        raise ValueError(f"Unsupported checkpoint selection metric {selection_metric!r}.")

    effective_metric = selection_metric
    if effective_metric == "auto":
        effective_metric = (
            "generation"
            if "generation_selection_score" in candidate or "generation_selection_score" in current
            else "recovery"
        )

    if effective_metric == "generation":
        candidate_generation = float(candidate.get("generation_selection_score", float("-inf")))
        current_generation = float(current.get("generation_selection_score", float("-inf")))
        if candidate_generation > current_generation:
            return candidate
        if not math.isclose(candidate_generation, current_generation, abs_tol=1e-12):
            return current

    candidate_recovery = float(candidate["recovered_zero_shot_regression_fraction"])
    current_recovery = float(current["recovered_zero_shot_regression_fraction"])
    if candidate_recovery > current_recovery:
        return candidate
    if math.isclose(candidate_recovery, current_recovery, abs_tol=1e-12) and float(candidate["loss"]) < float(current["loss"]):
        return candidate
    return current


def should_eval_checkpoint(step: int, steps: int, interval: int) -> bool:
    if interval <= 0:
        return False
    step_number = step + 1
    return step_number % interval == 0 or step_number == steps


def quality_gate_summary(reference_loss: float, zero_shot_loss: float, trained_loss: float) -> dict[str, object]:
    zero_delta = zero_shot_loss - reference_loss
    trained_delta = trained_loss - reference_loss
    recovered = (zero_shot_loss - trained_loss) / zero_delta if zero_delta > 0 else 0.0
    return {
        "zero_shot_loss_delta": zero_delta,
        "trained_loss_delta": trained_delta,
        "zero_shot_regressed_vs_reference": zero_shot_loss > reference_loss,
        "trained_beats_zero_shot": trained_loss < zero_shot_loss,
        "trained_beats_reference": trained_loss < reference_loss,
        "recovered_zero_shot_regression_fraction": recovered,
    }


def run_tiny_training_steps(
    model: nn.Module,
    setup: QwenBlockCyclingSetup,
    batch_pool: torch.Tensor,
    *,
    steps: int,
    rotate_every: int,
    batch_size: int,
    lambda_start: float,
    lambda_end: float,
    schedule: str = "linear",
    eval_batches: torch.Tensor | None = None,
    reference_loss: float | None = None,
    zero_shot_loss: float | None = None,
    eval_checkpoint_every: int = 0,
    restore_best_checkpoint: bool = False,
    distill_weight: float = 0.0,
    distill_temperature: float = 2.0,
    distill_teacher_mode: str = "online",
    distill_token_mode: str = "all",
    eval_generation_fn=None,
    checkpoint_selection: str = "recovery",
    train_objective: str = "lm",
) -> dict[str, object]:
    if eval_checkpoint_every > 0 and (eval_batches is None or reference_loss is None or zero_shot_loss is None):
        raise ValueError("eval_batches, reference_loss, and zero_shot_loss are required when eval_checkpoint_every > 0.")
    if checkpoint_selection not in CHECKPOINT_SELECTION_MODES:
        raise ValueError(f"Unsupported checkpoint_selection {checkpoint_selection!r}.")
    if checkpoint_selection == "generation" and eval_generation_fn is None:
        raise ValueError("checkpoint_selection='generation' requires eval_generation_fn.")
    if train_objective not in TRAIN_OBJECTIVES:
        raise ValueError(f"Unsupported train_objective {train_objective!r}.")
    if distill_weight < 0:
        raise ValueError("distill_weight must be non-negative.")
    if distill_temperature <= 0:
        raise ValueError("distill_temperature must be positive.")
    if distill_teacher_mode not in SUPPORTED_DISTILL_TEACHER_MODES:
        raise ValueError(f"Unsupported distill_teacher_mode {distill_teacher_mode!r}.")
    if distill_token_mode not in SUPPORTED_DISTILL_TOKEN_MODES:
        raise ValueError(f"Unsupported distill_token_mode {distill_token_mode!r}.")

    teacher_cache = None
    if distill_weight > 0 and distill_teacher_mode == "cached-lambda0":
        teacher_cache = build_lambda0_teacher_cache(model, batch_pool)
    hooks = register_block_cycling_hooks(setup.blocks, setup.optimizer)
    losses: list[float] = []
    task_losses: list[float] = []
    distill_losses: list[float] = []
    batch_indices_seen: list[list[int]] = []
    eval_checkpoints: list[dict[str, object]] = []
    best_eval_checkpoint: dict[str, object] | None = None
    best_snapshot: list[dict[str, torch.Tensor | None]] | None = None
    start = time.perf_counter()

    try:
        model.train()
        for step in range(steps):
            block_idx = (step // rotate_every) % len(setup.blocks)
            if setup.optimizer.active_block_idx != block_idx:
                setup.optimizer.set_active_block(block_idx)

            lam = lambda_schedule(step, steps, lambda_start, lambda_end, schedule)
            payload = select_training_batch_payload(batch_pool, step, batch_size)
            input_ids = payload["input_ids"]
            labels = payload["labels"]
            batch_indices = payload["indices"]

            teacher_logits = None
            if distill_weight > 0:
                if distill_teacher_mode == "cached-lambda0":
                    teacher_logits = select_cached_teacher_logits(teacher_cache, batch_indices, input_ids.device)
                else:
                    set_bitlinear_lambda(model, 0.0)
                    model.eval()
                    with torch.no_grad():
                        teacher_logits = model(input_ids=input_ids).logits.detach()
                    model.train()

            set_bitlinear_lambda(model, lam)
            out = model(input_ids=input_ids, labels=labels)
            task_loss = out.loss
            distill = (
                distillation_loss(
                    out.logits,
                    teacher_logits,
                    temperature=distill_temperature,
                    token_mask=distillation_token_mask(payload, distill_token_mode),
                )
                if teacher_logits is not None
                else out.loss.new_zeros(())
            )
            total_loss = task_loss + (distill_weight * distill)
            total_loss.backward()
            losses.append(float(total_loss.detach().cpu()))
            task_losses.append(float(task_loss.detach().cpu()))
            distill_losses.append(float(distill.detach().cpu()))
            batch_indices_seen.append(batch_indices)

            print(
                f"  step={step + 1}/{steps} "
                f"active_block={setup.optimizer.active_block_idx} "
                f"batch_indices={batch_indices} "
                f"lambda={lam:.3f} "
                f"loss={losses[-1]:.4f} "
                f"task_loss={task_losses[-1]:.4f} "
                f"distill_loss={distill_losses[-1]:.4f}"
            )

            if should_eval_checkpoint(step, steps, eval_checkpoint_every):
                set_bitlinear_lambda(model, 1.0)
                metrics = evaluate_text_loss(model, eval_batches)
                quality = quality_gate_summary(reference_loss, zero_shot_loss, metrics["loss"])
                checkpoint = {"step": step + 1, **metrics, **quality}
                if eval_generation_fn is not None:
                    generation_quality = eval_generation_fn(model)
                    checkpoint["generation_quality"] = generation_quality
                    checkpoint["generation_selection_score"] = generation_quality_selection_score(generation_quality)
                eval_checkpoints.append(checkpoint)
                chosen = choose_better_eval_checkpoint(
                    best_eval_checkpoint,
                    checkpoint,
                    selection_metric=checkpoint_selection,
                )
                if chosen is checkpoint:
                    best_eval_checkpoint = checkpoint
                    if restore_best_checkpoint:
                        best_snapshot = capture_bitlinear_weights(model)
                print(
                    f"  eval_checkpoint step={step + 1}/{steps} "
                    f"lambda=1.000 loss={metrics['loss']:.4f} "
                    f"recovery={quality['recovered_zero_shot_regression_fraction']:.4f}"
                )
                model.train()
    finally:
        for hook in hooks:
            hook.remove()

    if restore_best_checkpoint and best_snapshot is not None:
        restore_bitlinear_weights(model, best_snapshot)

    elapsed = time.perf_counter() - start
    return {
        "steps": steps,
        "schedule": schedule,
        "eval_checkpoint_every": eval_checkpoint_every,
        "restore_best_checkpoint": restore_best_checkpoint,
        "restored_best_checkpoint": bool(restore_best_checkpoint and best_snapshot is not None),
        "checkpoint_selection": checkpoint_selection,
        "train_objective": train_objective,
        "distill_weight": distill_weight,
        "distill_temperature": distill_temperature,
        "distill_teacher_mode": distill_teacher_mode,
        "distill_token_mode": distill_token_mode,
        "cached_teacher_rows": int(teacher_cache.shape[0]) if teacher_cache is not None else 0,
        "eval_checkpoints": eval_checkpoints,
        "best_eval_checkpoint": best_eval_checkpoint,
        "elapsed_seconds": elapsed,
        "losses": losses,
        "task_losses": task_losses,
        "distill_losses": distill_losses,
        "final_loss": losses[-1] if losses else None,
        "final_task_loss": task_losses[-1] if task_losses else None,
        "final_distill_loss": distill_losses[-1] if distill_losses else None,
        "batch_indices_seen": batch_indices_seen,
        "optimizer_state_entries": len(setup.optimizer.state),
    }


def parse_float_list(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def _parse_recipe_value(key: str, value: str):
    if key in {
        "steps",
        "batch_size",
        "seq_len",
        "train_batches",
        "eval_batches",
        "rotate_every",
        "eval_checkpoint_every",
        "generation_records",
        "max_new_tokens",
        "checkpoint_generation_records",
        "checkpoint_max_new_tokens",
    }:
        return int(value)
    if key in {"lr", "inactive_lr", "lambda_start", "lambda_end", "budget_mb", "distill_weight", "distill_temperature"}:
        return float(value)
    if key in {"use_checkpoint", "restore_best_checkpoint"}:
        return value.lower() not in {"0", "false", "no", "off"}
    return value


def parse_sweep_recipe(spec: str) -> dict[str, object]:
    name, _, body = spec.partition(":")
    recipe: dict[str, object] = {"name": name}
    if body:
        for item in body.split(","):
            if not item.strip():
                continue
            key, sep, value = item.partition("=")
            if not sep:
                raise ValueError(f"Invalid sweep recipe item {item!r}; expected key=value.")
            key = key.strip().replace("-", "_")
            recipe[key] = _parse_recipe_value(key, value.strip())
    return recipe


def lambda_curve_entry(curve: list[dict[str, object]], lambda_value: float) -> dict[str, object] | None:
    for entry in curve:
        if math.isclose(float(entry["lambda"]), lambda_value, abs_tol=1e-9):
            return entry
    return None


def summarize_quality_report(report: dict[str, object], recipe: dict[str, object], recovery_target: float) -> dict[str, object]:
    lambda_one = lambda_curve_entry(report.get("lambda_curve", []), 1.0)
    quality_at_one = lambda_one if lambda_one is not None else report["quality"]
    peak_mb = report["after_training"]["peak_allocated_mb"]
    recovery = quality_at_one["recovered_zero_shot_regression_fraction"]
    return {
        "name": recipe["name"],
        "dtype": report["dtype"],
        "schedule": report["schedule"],
        "scaling_mode": report.get("scaling_mode"),
        "target_family": report.get("target_family"),
        "steps": report["training"]["steps"],
        "lr": report.get("lr"),
        "inactive_lr": report.get("inactive_lr"),
        "distill_weight": report.get("distill_weight"),
        "distill_temperature": report.get("distill_temperature"),
        "distill_teacher_mode": report.get("distill_teacher_mode"),
        "distill_token_mode": report.get("distill_token_mode"),
        "lambda_1_loss": quality_at_one["loss"] if "loss" in quality_at_one else report["trained_lambda_end"]["loss"],
        "recovery_at_lambda_1": recovery,
        "peak_allocated_mb": peak_mb,
        "under_budget": report["under_budget"],
        "target_met": bool(report["under_budget"] and recovery >= recovery_target),
    }


def safe_print(text: str) -> None:
    """Print *text* to stdout safely, encoding with fallback if CP1252/etc. fails."""
    try:
        sys.stdout.write(text + "\n")
        sys.stdout.flush()
    except UnicodeEncodeError:
        enc = sys.stdout.encoding or "utf-8"
        sys.stdout.write(text.encode(enc, errors="replace").decode(enc) + "\n")
        sys.stdout.flush()


def print_report(report: dict[str, object]) -> None:
    safe_print("\n" + "=" * 88)
    safe_print("QWEN VRAM SMOKE REPORT")
    safe_print("=" * 88)
    for key, value in report.items():
        if isinstance(value, dict):
            safe_print(f"{key}:")
            for inner_key, inner_value in value.items():
                if isinstance(inner_value, float):
                    safe_print(f"  {inner_key}: {inner_value:.2f}")
                else:
                    safe_print(f"  {inner_key}: {inner_value}")
        else:
            safe_print(f"{key}: {value}")
    safe_print("=" * 88)



def json_safe_report(value):
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: json_safe_report(inner_value) for key, inner_value in value.items()}
    if isinstance(value, list):
        return [json_safe_report(item) for item in value]
    return value


def write_json_report(report: dict[str, object], path: str | None) -> None:
    if not path:
        return
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
    print(f"JSON report written to {out_path}")


def run_dry_run(args) -> dict[str, object]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading {args.model_name} on {device} with dtype={args.dtype}...")
    model = load_qwen_model(args.model_name, dtype, device)
    after_load = cuda_memory_snapshot(device)

    target_modules = target_modules_for_family(args.target_family)
    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=args.lambda_start,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
        target_modules=target_modules,
        scaling_mode=args.scaling_mode,
    )
    after_setup = cuda_memory_snapshot(device)

    report = {
        "mode": "dry-run",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "scaling_mode": args.scaling_mode,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "budget_mb": args.budget_mb,
        "under_budget": after_setup["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "after_load": after_load,
        "after_setup": after_setup,
    }
    print_report(report)
    return report


def run_train_smoke(args) -> dict[str, object]:
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading {args.model_name} on {device} with dtype={args.dtype}...")
    model = load_qwen_model(args.model_name, dtype, device)
    after_load = cuda_memory_snapshot(device)

    target_modules = target_modules_for_family(args.target_family)
    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=args.lambda_start,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
        target_modules=target_modules,
        scaling_mode=args.scaling_mode,
    )
    after_setup = cuda_memory_snapshot(device)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    print("Running tiny random-token training smoke...")
    input_ids = make_random_batch(model, args.batch_size, args.seq_len, device, args.seed)
    training = run_tiny_training_steps(
        model,
        setup,
        input_ids,
        steps=args.steps,
        rotate_every=args.rotate_every,
        batch_size=args.batch_size,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
        schedule=args.schedule,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        distill_teacher_mode=args.distill_teacher_mode,
        distill_token_mode=args.distill_token_mode,
    )
    after_training = cuda_memory_snapshot(device)

    report = {
        "mode": "train-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "schedule": args.schedule,
        "scaling_mode": args.scaling_mode,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "lr": args.lr,
        "inactive_lr": args.inactive_lr,
        "distill_weight": args.distill_weight,
        "distill_temperature": args.distill_temperature,
        "distill_teacher_mode": args.distill_teacher_mode,
        "distill_token_mode": args.distill_token_mode,
        "lambda_start": args.lambda_start,
        "lambda_end": args.lambda_end,
        "budget_mb": args.budget_mb,
        "under_budget": after_training["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "training": training,
        "after_load": after_load,
        "after_setup": after_setup,
        "after_training": after_training,
    }
    print_report(report)
    return report


def run_quality_smoke(args) -> dict[str, object]:
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(args.dtype)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    print(f"Loading tokenizer and {args.model_name} on {device} with dtype={args.dtype}...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = load_qwen_model(args.model_name, dtype, device)
    after_load = cuda_memory_snapshot(device)

    corpus_rows: list[dict[str, object]] = []
    if args.corpus_jsonl:
        corpus_rows = load_eval_corpus(args.corpus_jsonl)
        train_texts = corpus_texts_for_split(corpus_rows, args.train_split)
        eval_texts = corpus_texts_for_split(corpus_rows, args.eval_split)
        if args.train_objective == "qa-sft":
            train_batches = build_qa_sft_batches(
                tokenizer,
                corpus_prompt_records(corpus_rows, args.train_split),
                args.seq_len,
                args.train_batches,
                device,
            )
        elif args.train_objective == "mixed-lm-qa-sft":
            train_batches = build_mixed_lm_qa_sft_batches(
                tokenizer,
                train_texts,
                corpus_prompt_records(corpus_rows, args.train_split),
                args.seq_len,
                args.train_batches,
                args.mixed_qa_ratio,
                device,
            )
        else:
            train_batches = build_text_batches(tokenizer, train_texts, args.seq_len, args.train_batches, device)
        eval_batches = build_text_batches(tokenizer, eval_texts, args.seq_len, args.eval_batches, device)
    else:
        if args.train_objective != "lm":
            raise ValueError(f"--train-objective {args.train_objective} requires --corpus-jsonl.")
        texts = load_quality_texts(args.quality_text)
        if args.quality_split == "interleaved":
            train_batches = build_strided_text_batches(
                tokenizer,
                texts,
                args.seq_len,
                args.train_batches,
                device,
                start_window=0,
                window_stride=2,
            )
            eval_batches = build_strided_text_batches(
                tokenizer,
                texts,
                args.seq_len,
                args.eval_batches,
                device,
                start_window=1,
                window_stride=2,
            )
        else:
            train_batches = build_text_batches(tokenizer, texts, args.seq_len, args.train_batches, device)
            eval_batches = build_text_batches(tokenizer, list(reversed(texts)), args.seq_len, args.eval_batches, device)

    if args.corpus_jsonl and args.train_split == args.eval_split:
        raise ValueError("quality-smoke corpus mode requires train_split and eval_split to be different.")
    checkpoint_generation_records = []
    if args.checkpoint_generation_records > 0:
        if not corpus_rows:
            raise ValueError("--checkpoint-generation-records requires --corpus-jsonl.")
        checkpoint_generation_records = corpus_prompt_records(corpus_rows, args.checkpoint_generation_split)
    if args.checkpoint_selection == "generation" and not checkpoint_generation_records:
        raise ValueError("--checkpoint-selection generation requires --checkpoint-generation-records > 0.")

    target_modules = target_modules_for_family(args.target_family)
    print("Preparing BitLinear surgery and BlockCyclingOptimizer...")
    setup = prepare_qwen_for_block_cycling(
        model,
        use_checkpoint=args.use_checkpoint,
        lambda_value=0.0,
        lr=args.lr,
        inactive_lr=args.inactive_lr,
        target_modules=target_modules,
        scaling_mode=args.scaling_mode,
    )
    after_setup = cuda_memory_snapshot(device)

    print("Evaluating lambda=0 continuous-reference loss...")
    set_bitlinear_lambda(model, 0.0)
    reference = evaluate_text_loss(model, eval_batches)

    print("Evaluating lambda=1 zero-shot ternary loss...")
    set_bitlinear_lambda(model, 1.0)
    zero_shot = evaluate_text_loss(model, eval_batches)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    eval_generation_fn = None
    if checkpoint_generation_records:
        def eval_generation_fn(eval_model):
            return evaluate_generation_quality(
                eval_model,
                tokenizer,
                checkpoint_generation_records,
                device,
                max_records=args.checkpoint_generation_records,
                max_new_tokens=args.checkpoint_max_new_tokens,
            )

    print("Running short real-text lambda-ramp training smoke...")
    training = run_tiny_training_steps(
        model,
        setup,
        train_batches,
        steps=args.steps,
        rotate_every=args.rotate_every,
        batch_size=args.batch_size,
        lambda_start=args.lambda_start,
        lambda_end=args.lambda_end,
        schedule=args.schedule,
        eval_batches=eval_batches,
        reference_loss=reference["loss"],
        zero_shot_loss=zero_shot["loss"],
        eval_checkpoint_every=args.eval_checkpoint_every,
        restore_best_checkpoint=args.restore_best_checkpoint,
        distill_weight=args.distill_weight,
        distill_temperature=args.distill_temperature,
        distill_teacher_mode=args.distill_teacher_mode,
        distill_token_mode=args.distill_token_mode,
        eval_generation_fn=eval_generation_fn,
        checkpoint_selection=args.checkpoint_selection,
        train_objective=args.train_objective,
    )

    print("Evaluating post-training loss at lambda_end...")
    set_bitlinear_lambda(model, args.lambda_end)
    trained = evaluate_text_loss(model, eval_batches)
    print(f"Evaluating post-training lambda curve: {args.eval_lambdas}...")
    eval_lambdas = parse_float_list(args.eval_lambdas)
    lambda_curve = evaluate_lambda_curve(model, eval_batches, eval_lambdas, reference["loss"], zero_shot["loss"])
    generation_quality = None
    if args.generation_records > 0:
        if not corpus_rows:
            raise ValueError("--generation-records requires --corpus-jsonl so prompts and expected answers are available.")
        set_bitlinear_lambda(model, args.lambda_end)
        generation_quality = evaluate_generation_quality(
            model,
            tokenizer,
            corpus_prompt_records(corpus_rows, args.generation_split),
            device,
            max_records=args.generation_records,
            max_new_tokens=args.max_new_tokens,
        )
    after_training = cuda_memory_snapshot(device)

    quality = quality_gate_summary(reference["loss"], zero_shot["loss"], trained["loss"])
    report = {
        "mode": "quality-smoke",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "use_checkpoint": args.use_checkpoint,
        "batch_size": args.batch_size,
        "seq_len": args.seq_len,
        "schedule": args.schedule,
        "scaling_mode": args.scaling_mode,
        "target_family": args.target_family,
        "target_modules": list(target_modules),
        "train_objective": args.train_objective,
        "mixed_qa_ratio": args.mixed_qa_ratio if args.train_objective == "mixed-lm-qa-sft" else None,
        "quality_split": args.quality_split,
        "corpus_jsonl": args.corpus_jsonl,
        "train_split": args.train_split,
        "eval_split": args.eval_split,
        "generation_split": args.generation_split,
        "checkpoint_selection": args.checkpoint_selection,
        "checkpoint_generation_split": args.checkpoint_generation_split,
        "checkpoint_generation_records": args.checkpoint_generation_records,
        "checkpoint_max_new_tokens": args.checkpoint_max_new_tokens,
        "train_batches": args.train_batches,
        "eval_batches": args.eval_batches,
        "generation_records": args.generation_records,
        "max_new_tokens": args.max_new_tokens,
        "lr": args.lr,
        "inactive_lr": args.inactive_lr,
        "distill_weight": args.distill_weight,
        "distill_temperature": args.distill_temperature,
        "distill_teacher_mode": args.distill_teacher_mode,
        "distill_token_mode": args.distill_token_mode,
        "lambda_start": args.lambda_start,
        "lambda_end": args.lambda_end,
        "budget_mb": args.budget_mb,
        "under_budget": after_training["peak_allocated_mb"] <= args.budget_mb if device.type == "cuda" else None,
        "setup": setup.summary(),
        "reference_lambda0": reference,
        "zero_shot_lambda1": zero_shot,
        "trained_lambda_end": trained,
        "lambda_curve": lambda_curve,
        "generation_quality": generation_quality,
        "quality": quality,
        "training": training,
        "after_load": after_load,
        "after_setup": after_setup,
        "after_training": after_training,
    }
    print_report(report)
    return report


def default_sweep_recipes() -> list[str]:
    common = "steps=28,lr=0.0001,inactive_lr=0,lambda_start=0,lambda_end=1"
    return [
        f"linear28:schedule=linear,{common}",
        f"cosine28:schedule=cosine,{common}",
        f"hold28:schedule=hold-low-then-ramp,{common}",
        "ramp_hold56:schedule=ramp-then-hold,steps=56,lr=0.0001,inactive_lr=0,lambda_start=0,lambda_end=1",
        f"two_stage28:schedule=two-stage,{common}",
        "full28:schedule=full-ternary,steps=28,lr=0.0001,inactive_lr=0,lambda_start=1,lambda_end=1",
    ]


def run_sweep(args) -> dict[str, object]:
    recipes = [parse_sweep_recipe(spec) for spec in (args.sweep_recipe or default_sweep_recipes())]
    reports = []
    summary = []

    for recipe in recipes:
        recipe_args = argparse.Namespace(**vars(args))
        recipe_args.mode = "quality-smoke"
        recipe_args.json_out = None
        for key, value in recipe.items():
            if key != "name":
                setattr(recipe_args, key, value)

        print("\n" + "#" * 88)
        print(f"SWEEP RECIPE: {recipe['name']}")
        print("#" * 88)
        report = run_quality_smoke(recipe_args)
        reports.append({"recipe": recipe, "report": report})
        summary.append(summarize_quality_report(report, recipe, args.recovery_target))

    best = max(summary, key=lambda row: row["recovery_at_lambda_1"]) if summary else None
    sweep_report = {
        "mode": "sweep",
        "model_name": args.model_name,
        "quality_text": args.quality_text,
        "eval_lambdas": parse_float_list(args.eval_lambdas),
        "recovery_target": args.recovery_target,
        "budget_mb": args.budget_mb,
        "summary": summary,
        "best": best,
        "reports": reports,
    }
    print_report({"mode": "sweep", "best": best, "summary": summary})
    return sweep_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("dry-run", "train-smoke", "quality-smoke", "sweep"), default="dry-run")
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="float32")
    parser.add_argument("--budget-mb", type=float, default=VRAM_BUDGET_MB)
    parser.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    parser.set_defaults(use_checkpoint=True)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--inactive-lr", type=float, default=1e-5)
    parser.add_argument("--distill-weight", type=float, default=0.0)
    parser.add_argument("--distill-temperature", type=float, default=2.0)
    parser.add_argument("--distill-teacher-mode", choices=SUPPORTED_DISTILL_TEACHER_MODES, default="online")
    parser.add_argument("--distill-token-mode", choices=SUPPORTED_DISTILL_TOKEN_MODES, default="all")
    parser.add_argument("--train-objective", choices=TRAIN_OBJECTIVES, default="lm")
    parser.add_argument("--mixed-qa-ratio", type=float, default=0.5)
    parser.add_argument("--schedule", choices=SUPPORTED_SCHEDULES, default="linear")
    parser.add_argument("--scaling-mode", choices=SUPPORTED_SCALING_MODES, default="mean")
    parser.add_argument("--target-family", choices=tuple(TARGET_FAMILIES), default="all")
    parser.add_argument("--lambda-start", type=float, default=0.0)
    parser.add_argument("--lambda-end", type=float, default=0.1)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=32)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--rotate-every", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--quality-text", default=None)
    parser.add_argument("--quality-split", choices=("edge", "interleaved"), default="edge")
    parser.add_argument("--corpus-jsonl", default=None)
    parser.add_argument("--train-split", choices=VALID_CORPUS_SPLITS, default="train")
    parser.add_argument("--eval-split", choices=VALID_CORPUS_SPLITS, default="validation")
    parser.add_argument("--generation-split", choices=VALID_CORPUS_SPLITS, default="test")
    parser.add_argument("--train-batches", type=int, default=2)
    parser.add_argument("--eval-batches", type=int, default=2)
    parser.add_argument("--generation-records", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--eval-lambdas", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--eval-checkpoint-every", type=int, default=0)
    parser.add_argument("--restore-best-checkpoint", action="store_true")
    parser.add_argument("--checkpoint-selection", choices=CHECKPOINT_SELECTION_MODES, default="recovery")
    parser.add_argument("--checkpoint-generation-split", choices=VALID_CORPUS_SPLITS, default="validation")
    parser.add_argument("--checkpoint-generation-records", type=int, default=0)
    parser.add_argument("--checkpoint-max-new-tokens", type=int, default=32)
    parser.add_argument("--sweep-recipe", action="append", default=None)
    parser.add_argument("--recovery-target", type=float, default=0.70)
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.mode == "dry-run":
        report = run_dry_run(args)
    elif args.mode == "train-smoke":
        report = run_train_smoke(args)
    elif args.mode == "quality-smoke":
        report = run_quality_smoke(args)
    else:
        report = run_sweep(args)
    write_json_report(report, args.json_out)


if __name__ == "__main__":
    main()
