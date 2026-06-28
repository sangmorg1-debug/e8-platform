"""
Evaluate uncompressed and optional standard-quantized Qwen baselines on the
same held-out corpus used by Project N compression proofs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_vram_smoke import (
    MODEL_NAME,
    build_text_batches,
    corpus_prompt_records,
    corpus_texts_for_split,
    cuda_memory_snapshot,
    evaluate_generation_quality,
    evaluate_text_loss,
    json_safe_report,
    load_eval_corpus,
    load_qwen_model,
    resolve_dtype,
)


def generation_selection_score(generation_quality: dict[str, object] | None) -> float:
    if not generation_quality:
        return float("-inf")
    return (
        float(generation_quality.get("exact_substring_rate", 0.0))
        + float(generation_quality.get("avg_token_overlap_f1", 0.0))
        + float(generation_quality.get("avg_expected_token_recall", 0.0))
    )


def summarize_baseline_results(results: list[dict[str, object]]) -> dict[str, object]:
    ok_results = [result for result in results if result.get("status") == "ok"]
    best_generation = None
    lowest_peak = None
    if ok_results:
        best_generation = max(
            ok_results,
            key=lambda result: generation_selection_score(result.get("generation_quality")),
        )
        lowest_peak = min(ok_results, key=lambda result: float(result.get("peak_allocated_mb", float("inf"))))
    return {
        "successful": len(ok_results),
        "failed": len(results) - len(ok_results),
        "best_generation": (
            {
                "name": best_generation["name"],
                "score": generation_selection_score(best_generation.get("generation_quality")),
            }
            if best_generation is not None
            else None
        ),
        "lowest_peak_mb": (
            {
                "name": lowest_peak["name"],
                "peak_allocated_mb": lowest_peak.get("peak_allocated_mb"),
            }
            if lowest_peak is not None
            else None
        ),
    }


def _empty_cuda_cache(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)


def evaluate_loaded_model(
    *,
    name: str,
    model,
    tokenizer,
    device: torch.device,
    eval_batches: torch.Tensor,
    generation_records: list[dict[str, object]],
    generation_records_limit: int,
    max_new_tokens: int,
    elapsed_load_seconds: float,
) -> dict[str, object]:
    model.eval()
    loss = evaluate_text_loss(model, eval_batches)
    generation_quality = None
    if generation_records_limit > 0:
        generation_quality = evaluate_generation_quality(
            model,
            tokenizer,
            generation_records,
            device,
            max_records=generation_records_limit,
            max_new_tokens=max_new_tokens,
        )
    peak = cuda_memory_snapshot(device)
    return {
        "name": name,
        "status": "ok",
        "loss": loss,
        "generation_quality": generation_quality,
        "load_seconds": elapsed_load_seconds,
        "peak_allocated_mb": peak.get("peak_allocated_mb"),
        "peak_reserved_mb": peak.get("peak_reserved_mb"),
        "memory": peak,
    }


def run_full_precision_baseline(args, tokenizer, device: torch.device, eval_batches, generation_records) -> dict[str, object]:
    _empty_cuda_cache(device)
    start = time.perf_counter()
    model = load_qwen_model(args.model_name, resolve_dtype(args.dtype), device)
    elapsed = time.perf_counter() - start
    try:
        return evaluate_loaded_model(
            name=f"full-{args.dtype}",
            model=model,
            tokenizer=tokenizer,
            device=device,
            eval_batches=eval_batches,
            generation_records=generation_records,
            generation_records_limit=args.generation_records,
            max_new_tokens=args.max_new_tokens,
            elapsed_load_seconds=elapsed,
        )
    finally:
        del model
        _empty_cuda_cache(device)


def _patch_set_submodule_if_missing() -> None:
    """Bitsandbytes >= 0.42 calls nn.Module.set_submodule() which was added in
    PyTorch 2.1.  On older torch builds this attribute is missing and causes an
    AttributeError before any quantization work is done.  We patch a minimal
    equivalent so quantization can proceed normally."""
    import torch.nn as nn
    if hasattr(nn.Module, "set_submodule"):
        return  # already present; nothing to do

    def _set_submodule(self, target: str, module: nn.Module) -> None:  # type: ignore[override]
        parts = target.split(".")
        parent = self
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], module)

    nn.Module.set_submodule = _set_submodule  # type: ignore[attr-defined]


def build_bnb_skip_modules(num_layers: int, exclude_start: int, exclude_end: int) -> list[str]:
    """Build the module list of layer names to leave unquantized (full precision)."""
    skip_modules = []
    if exclude_start > 0:
        skip_modules.extend([f"model.layers.{i}" for i in range(exclude_start)])
    if exclude_end > 0:
        skip_modules.extend([f"model.layers.{num_layers - 1 - i}" for i in range(exclude_end)])
    return skip_modules


def run_bitsandbytes_8bit_baseline(args, tokenizer, device: torch.device, eval_batches, generation_records) -> dict[str, object]:
    _empty_cuda_cache(device)
    start = time.perf_counter()
    try:
        _patch_set_submodule_if_missing()
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig

        config = AutoConfig.from_pretrained(args.model_name)
        num_layers = getattr(config, "num_hidden_layers", 28)
        skip_modules = build_bnb_skip_modules(
            num_layers,
            getattr(args, "exclude_start_layers", 0),
            getattr(args, "exclude_end_layers", 0),
        )

        quantization_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_skip_modules=skip_modules if skip_modules else None,
        )
        # Try explicit device assignment first; fall back to device_map="auto".
        load_kwargs = dict(
            quantization_config=quantization_config,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map={"": str(device)} if device.type == "cuda" else None,
                **load_kwargs,
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map="auto" if device.type == "cuda" else None,
                **load_kwargs,
            )
        elapsed = time.perf_counter() - start
        try:
            return evaluate_loaded_model(
                name="bitsandbytes-8bit",
                model=model,
                tokenizer=tokenizer,
                device=device,
                eval_batches=eval_batches,
                generation_records=generation_records,
                generation_records_limit=args.generation_records,
                max_new_tokens=args.max_new_tokens,
                elapsed_load_seconds=elapsed,
            )
        finally:
            del model
            _empty_cuda_cache(device)
    except Exception as exc:
        return {
            "name": "bitsandbytes-8bit",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "load_seconds": time.perf_counter() - start,
        }


def run_bitsandbytes_4bit_nf4_baseline(args, tokenizer, device: torch.device, eval_batches, generation_records) -> dict[str, object]:
    """4-bit NF4 baseline via bitsandbytes.  Uses a completely independent code
    path from the 8-bit baseline so it is unaffected by the set_submodule issue."""
    _empty_cuda_cache(device)
    start = time.perf_counter()
    try:
        _patch_set_submodule_if_missing()
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig, AutoConfig

        config = AutoConfig.from_pretrained(args.model_name)
        num_layers = getattr(config, "num_hidden_layers", 28)
        skip_modules = build_bnb_skip_modules(
            num_layers,
            getattr(args, "exclude_start_layers", 0),
            getattr(args, "exclude_end_layers", 0),
        )

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            llm_int8_skip_modules=skip_modules if skip_modules else None,
        )
        load_kwargs = dict(
            quantization_config=bnb_config,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        try:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map={"": str(device)} if device.type == "cuda" else None,
                **load_kwargs,
            )
        except Exception:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_name,
                device_map="auto" if device.type == "cuda" else None,
                **load_kwargs,
            )
        elapsed = time.perf_counter() - start
        try:
            return evaluate_loaded_model(
                name="bitsandbytes-4bit-nf4",
                model=model,
                tokenizer=tokenizer,
                device=device,
                eval_batches=eval_batches,
                generation_records=generation_records,
                generation_records_limit=args.generation_records,
                max_new_tokens=args.max_new_tokens,
                elapsed_load_seconds=elapsed,
            )
        finally:
            del model
            _empty_cuda_cache(device)
    except Exception as exc:
        return {
            "name": "bitsandbytes-4bit-nf4",
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
            "load_seconds": time.perf_counter() - start,
        }


def run_baseline_compare(args) -> dict[str, object]:
    from transformers import AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    corpus_rows = load_eval_corpus(args.corpus_jsonl)
    eval_texts = corpus_texts_for_split(corpus_rows, args.eval_split)
    eval_batches = build_text_batches(tokenizer, eval_texts, args.seq_len, args.eval_batches, device)
    generation_records = (
        corpus_prompt_records(corpus_rows, args.generation_split)
        if args.generation_records > 0
        else []
    )

    results = [
        run_full_precision_baseline(args, tokenizer, device, eval_batches, generation_records),
    ]
    if args.include_bitsandbytes_8bit:
        results.append(run_bitsandbytes_8bit_baseline(args, tokenizer, device, eval_batches, generation_records))
    if args.include_bnb_4bit:
        results.append(run_bitsandbytes_4bit_nf4_baseline(args, tokenizer, device, eval_batches, generation_records))

    return {
        "mode": "qwen-baseline-compare",
        "model_name": args.model_name,
        "device": str(device),
        "dtype": args.dtype,
        "corpus_jsonl": args.corpus_jsonl,
        "eval_split": args.eval_split,
        "generation_split": args.generation_split,
        "generation_records": args.generation_records,
        "max_new_tokens": args.max_new_tokens,
        "results": results,
        "summary": summarize_baseline_results(results),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-name", default=MODEL_NAME)
    parser.add_argument("--dtype", choices=("float32", "float16", "bfloat16"), default="bfloat16")
    parser.add_argument("--corpus-jsonl", default="benchmarks/qwen_eval_corpus_v4.jsonl")
    parser.add_argument("--eval-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--generation-split", choices=("train", "validation", "test"), default="validation")
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--eval-batches", type=int, default=8)
    parser.add_argument("--generation-records", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--exclude-start-layers", type=int, default=0,
                        help="Number of starting decoder layers to leave unquantized (full precision).")
    parser.add_argument("--exclude-end-layers", type=int, default=0,
                        help="Number of ending decoder layers to leave unquantized (full precision).")
    parser.add_argument("--include-bitsandbytes-8bit", action="store_true")
    parser.add_argument("--include-bnb-4bit", action="store_true", dest="include_bnb_4bit",
                        help="Include bitsandbytes 4-bit NF4 baseline (avoids set_submodule issue).")
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_baseline_compare(args)
    print(json.dumps(json_safe_report(report), indent=2, allow_nan=False))
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
        print(f"JSON report written to {out_path}")


if __name__ == "__main__":
    main()
