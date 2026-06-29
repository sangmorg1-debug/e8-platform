# Qwen Small-First Release Gate and Residual Init Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a small-first release gate, fair decoding profiles, and residual-SVD adapter initialization for Project N's Qwen3-0.6B adapter-on-packed path.

**Architecture:** Keep evaluation and recovery changes separate. `examples/qwen_vram_smoke.py` remains the shared generation metric/decoding utility surface, `examples/qwen_release_gate.py` becomes a post-hoc artifact comparator, and `neuro_symbolic/qwen_surgery.py` owns adapter initialization. GPU work is limited to a tiny smoke until unit tests and artifact gates prove the path is worth promoting.

**Tech Stack:** Python 3.11, PyTorch, Transformers, pytest, Project N local modules, JSON artifacts.

---

## File Structure

- Modify: `examples/qwen_vram_smoke.py`
  - Add deterministic distinct/gzip metrics.
  - Add decoding profile helpers.
  - Thread `decoding_profile` through generation evaluation.
- Modify: `examples/qwen_adapter_smoke.py`
  - Add `--decoding-profile`.
  - Add `--adapter-init {zero,residual_svd}`.
  - Record both values in JSON.
- Modify: `examples/qwen_baseline_compare.py`
  - Add `--decoding-profile`.
  - Record it in JSON.
- Create: `examples/qwen_release_gate.py`
  - Load baseline and candidate artifacts.
  - Extract NF4 and candidate generation quality.
  - Recompute missing distinct/gzip metrics from per-record generated text.
  - Emit pass/fail gate report and optional JSON.
- Modify: `neuro_symbolic/qwen_surgery.py`
  - Add adapter init choices.
  - Implement residual-SVD initialization on `LowRankAdapter`.
  - Thread init choice through `add_low_rank_adapters`.
- Modify: `neuro_symbolic/__init__.py`
  - Export any new public constants/functions if tests or scripts need them.
- Create: `tests/test_generation_release_gate.py`
  - Tests deterministic metrics and gate decisions.
- Create: `tests/test_decoding_profiles.py`
  - Tests profile mapping and generation plumbing without a real model.
- Create: `tests/test_residual_svd_adapter_init.py`
  - Tests residual-SVD math on toy modules.
- Do not modify: `tests/test_qwen_vram_smoke.py`
  - This file is already dirty from another change and must be left untouched.

---

### Task 1: Add Deterministic Generation Metrics

**Files:**
- Modify: `examples/qwen_vram_smoke.py`
- Test: `tests/test_generation_release_gate.py`

- [ ] **Step 1: Write failing metric tests**

Create `tests/test_generation_release_gate.py` with:

```python
from examples.qwen_vram_smoke import score_generation_text


def test_score_generation_text_reports_distinct_and_gzip_for_repetition():
    repeated = "alpha beta alpha beta alpha beta alpha beta"
    varied = "alpha beta gamma delta epsilon zeta eta theta"

    repeated_score = score_generation_text(repeated, "alpha beta")
    varied_score = score_generation_text(varied, "alpha beta")

    assert repeated_score["distinct_1"] < varied_score["distinct_1"]
    assert repeated_score["distinct_2"] < varied_score["distinct_2"]
    assert repeated_score["distinct_3"] < varied_score["distinct_3"]
    assert repeated_score["gzip_ratio"] > 1.0
    assert varied_score["gzip_ratio"] > 0.0


def test_score_generation_text_keeps_existing_overlap_fields():
    score = score_generation_text("water boils at 100 celsius", "100 celsius")

    assert score["exact_substring"] is True
    assert score["token_overlap_f1"] > 0.0
    assert score["expected_token_recall"] == 1.0
    assert score["repetition_2gram_rate"] == 0.0
    assert score["repetition_3gram_rate"] == 0.0
```

- [ ] **Step 2: Run metric tests and verify failure**

Run:

```powershell
python -m pytest tests\test_generation_release_gate.py -q
```

Expected: fail with `KeyError: 'distinct_1'` or equivalent missing metric.

- [ ] **Step 3: Implement metric helpers**

In `examples/qwen_vram_smoke.py`, add imports near the existing imports:

```python
import gzip
```

Add helpers near `_calculate_ngram_repetition`:

```python
def _calculate_distinct_ngram(tokens: list[str], n: int) -> float:
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams)


def _calculate_gzip_ratio(text: str) -> float:
    raw = text.encode("utf-8")
    if not raw:
        return 0.0
    compressed = gzip.compress(raw)
    return len(raw) / max(1, len(compressed))
```

Then update `score_generation_text(...)` after repetition metrics are computed:

```python
    distinct_1 = _calculate_distinct_ngram(generated_tokens, 1)
    distinct_2 = _calculate_distinct_ngram(generated_tokens, 2)
    distinct_3 = _calculate_distinct_ngram(generated_tokens, 3)
    gzip_ratio = _calculate_gzip_ratio(generated)
```

Add these fields to the returned dictionary:

```python
        "distinct_1": distinct_1,
        "distinct_2": distinct_2,
        "distinct_3": distinct_3,
        "gzip_ratio": gzip_ratio,
```

- [ ] **Step 4: Add aggregate fields**

In the zero-record branch of `evaluate_generation_quality(...)`, add:

```python
            "avg_distinct_1": 0.0,
            "avg_distinct_2": 0.0,
            "avg_distinct_3": 0.0,
            "avg_gzip_ratio": 0.0,
            "max_gzip_ratio": 0.0,
```

After `avg_sem_sim`, compute:

```python
    avg_distinct_1 = sum(float(row["score"].get("distinct_1", 0.0)) for row in rows) / count
    avg_distinct_2 = sum(float(row["score"].get("distinct_2", 0.0)) for row in rows) / count
    avg_distinct_3 = sum(float(row["score"].get("distinct_3", 0.0)) for row in rows) / count
    avg_gzip_ratio = sum(float(row["score"].get("gzip_ratio", 0.0)) for row in rows) / count
    max_gzip_ratio = max(float(row["score"].get("gzip_ratio", 0.0)) for row in rows)
```

Add these fields to the returned dictionary:

```python
        "avg_distinct_1": avg_distinct_1,
        "avg_distinct_2": avg_distinct_2,
        "avg_distinct_3": avg_distinct_3,
        "avg_gzip_ratio": avg_gzip_ratio,
        "max_gzip_ratio": max_gzip_ratio,
```

- [ ] **Step 5: Run metric tests and commit**

Run:

```powershell
python -m pytest tests\test_generation_release_gate.py -q
```

Expected: `2 passed`.

Commit only the touched files:

```powershell
git add examples\qwen_vram_smoke.py tests\test_generation_release_gate.py
git commit -m "feat: add deterministic generation loop metrics"
```

---

### Task 2: Add Decoding Profiles

**Files:**
- Modify: `examples/qwen_vram_smoke.py`
- Modify: `examples/qwen_adapter_smoke.py`
- Modify: `examples/qwen_baseline_compare.py`
- Test: `tests/test_decoding_profiles.py`

- [ ] **Step 1: Write failing decoding profile tests**

Create `tests/test_decoding_profiles.py` with:

```python
import torch

from examples.qwen_vram_smoke import generation_kwargs_for_profile, generate_completion_text


def test_generation_kwargs_for_profile_preserves_greedy_default():
    kwargs = generation_kwargs_for_profile("greedy")

    assert kwargs == {"do_sample": False}


def test_generation_kwargs_for_profile_adds_no_repeat_constraints():
    kwargs = generation_kwargs_for_profile("no_repeat")

    assert kwargs["do_sample"] is False
    assert kwargs["no_repeat_ngram_size"] == 3
    assert kwargs["repetition_penalty"] == 1.15


def test_generation_kwargs_for_profile_rejects_unknown_profile():
    try:
        generation_kwargs_for_profile("unknown")
    except ValueError as exc:
        assert "Unknown decoding profile" in str(exc)
    else:
        raise AssertionError("unknown decoding profile should fail")


class FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, prompt, return_tensors):
        assert return_tensors == "pt"
        return {
            "input_ids": torch.tensor([[2, 3]], dtype=torch.long),
            "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
        }

    def decode(self, completion_ids, skip_special_tokens):
        assert skip_special_tokens is True
        return "decoded completion"


class FakeModel:
    def __init__(self):
        self.kwargs = None

    def eval(self):
        return self

    def generate(self, **kwargs):
        self.kwargs = kwargs
        return torch.tensor([[2, 3, 4, 5]], dtype=torch.long)


def test_generate_completion_text_threads_profile_kwargs():
    model = FakeModel()
    tokenizer = FakeTokenizer()

    text = generate_completion_text(
        model,
        tokenizer,
        "prompt",
        torch.device("cpu"),
        max_new_tokens=8,
        decoding_profile="no_repeat",
    )

    assert text == "decoded completion"
    assert model.kwargs["max_new_tokens"] == 8
    assert model.kwargs["do_sample"] is False
    assert model.kwargs["no_repeat_ngram_size"] == 3
    assert model.kwargs["repetition_penalty"] == 1.15
```

- [ ] **Step 2: Run decoding tests and verify failure**

Run:

```powershell
python -m pytest tests\test_decoding_profiles.py -q
```

Expected: fail because `generation_kwargs_for_profile` does not exist or `generate_completion_text` does not accept `decoding_profile`.

- [ ] **Step 3: Implement profile helper and generation plumbing**

In `examples/qwen_vram_smoke.py`, add near the generation functions:

```python
DECODING_PROFILES = ("greedy", "no_repeat", "sample_guarded")


def generation_kwargs_for_profile(profile: str) -> dict[str, object]:
    if profile == "greedy":
        return {"do_sample": False}
    if profile == "no_repeat":
        return {
            "do_sample": False,
            "no_repeat_ngram_size": 3,
            "repetition_penalty": 1.15,
        }
    if profile == "sample_guarded":
        return {
            "do_sample": True,
            "temperature": 0.6,
            "top_p": 0.95,
            "repetition_penalty": 1.15,
        }
    raise ValueError(f"Unknown decoding profile: {profile}")
```

Update `generate_completion_text(...)` signature:

```python
    decoding_profile: str = "greedy",
```

Before `model.generate(...)`, add:

```python
    generation_kwargs = generation_kwargs_for_profile(decoding_profile)
```

Then replace the hard-coded `do_sample=False` argument with:

```python
        **generation_kwargs,
```

Update `evaluate_generation_quality(...)` signature:

```python
    decoding_profile: str = "greedy",
```

Pass it into `generate_completion_text(...)`:

```python
            decoding_profile=decoding_profile,
```

Add to every returned generation-quality dictionary:

```python
            "decoding_profile": decoding_profile,
```

and:

```python
        "decoding_profile": decoding_profile,
```

- [ ] **Step 4: Add CLI flags and record profile in adapter/baseline reports**

In `examples/qwen_adapter_smoke.py`, import `DECODING_PROFILES` from `examples.qwen_vram_smoke`.

Add parser argument:

```python
    parser.add_argument("--decoding-profile", choices=DECODING_PROFILES, default="greedy")
```

Pass `decoding_profile=args.decoding_profile` into both `evaluate_generation_quality(...)` calls:

```python
                decoding_profile=args.decoding_profile,
```

and:

```python
            decoding_profile=args.decoding_profile,
```

Add to the report:

```python
        "decoding_profile": args.decoding_profile,
```

In `examples/qwen_baseline_compare.py`, import `DECODING_PROFILES`, add:

```python
    parser.add_argument("--decoding-profile", choices=DECODING_PROFILES, default="greedy")
```

Thread `decoding_profile=args.decoding_profile` through `evaluate_loaded_model(...)` and into its `evaluate_generation_quality(...)` call. Add `"decoding_profile": args.decoding_profile` to the top-level report and to each result emitted by `evaluate_loaded_model(...)`.

- [ ] **Step 5: Run decoding tests and focused compile**

Run:

```powershell
python -m pytest tests\test_decoding_profiles.py -q
python -m py_compile examples\qwen_vram_smoke.py examples\qwen_adapter_smoke.py examples\qwen_baseline_compare.py
```

Expected: decoding tests pass and compile exits with code 0.

- [ ] **Step 6: Commit decoding profiles**

```powershell
git add examples\qwen_vram_smoke.py examples\qwen_adapter_smoke.py examples\qwen_baseline_compare.py tests\test_decoding_profiles.py
git commit -m "feat: add Qwen decoding profiles"
```

---

### Task 3: Add Release Gate Script

**Files:**
- Create: `examples/qwen_release_gate.py`
- Modify: `tests/test_generation_release_gate.py`

- [ ] **Step 1: Write failing release gate tests**

Append to `tests/test_generation_release_gate.py`:

```python
from examples.qwen_release_gate import (
    extract_generation_quality,
    recompute_missing_loop_metrics,
    run_release_gate,
)


def _quality(**overrides):
    base = {
        "count": 2,
        "exact_substring_rate": 0.1,
        "avg_token_overlap_f1": 0.24,
        "avg_expected_token_recall": 0.40,
        "avg_repetition_2gram_rate": 0.20,
        "avg_repetition_3gram_rate": 0.15,
        "avg_semantic_similarity": 0.48,
        "avg_distinct_1": 0.90,
        "avg_distinct_2": 0.85,
        "avg_distinct_3": 0.80,
        "avg_gzip_ratio": 1.20,
        "max_gzip_ratio": 2.00,
        "records": [],
    }
    base.update(overrides)
    return base


def test_extract_generation_quality_handles_adapter_and_baseline_shapes():
    assert extract_generation_quality({"source_generation_quality": _quality()})["count"] == 2
    assert extract_generation_quality({"generation_quality": _quality()})["count"] == 2

    baseline = {
        "results": [
            {"name": "full-bfloat16", "status": "ok", "generation_quality": _quality(count=1)},
            {"name": "bitsandbytes-4bit-nf4", "status": "ok", "generation_quality": _quality(count=3)},
        ]
    }
    assert extract_generation_quality(baseline, preferred_name="bitsandbytes-4bit-nf4")["count"] == 3


def test_recompute_missing_loop_metrics_uses_record_text():
    quality = {
        "records": [
            {"generated": "alpha beta alpha beta alpha beta", "expected": "alpha beta", "score": {}},
            {"generated": "gamma delta epsilon zeta", "expected": "gamma", "score": {}},
        ]
    }

    enriched = recompute_missing_loop_metrics(quality)

    assert enriched["avg_distinct_1"] > 0.0
    assert enriched["avg_distinct_2"] > 0.0
    assert enriched["max_gzip_ratio"] > 0.0


def test_release_gate_fails_repetitive_candidate_even_with_good_f1():
    baseline = {"generation_quality": _quality()}
    candidate = {
        "source_generation_quality": _quality(
            avg_token_overlap_f1=0.23,
            avg_expected_token_recall=0.38,
            exact_substring_rate=0.1,
            avg_repetition_2gram_rate=0.45,
            avg_repetition_3gram_rate=0.40,
            max_gzip_ratio=5.0,
        ),
        "source_peak": {"peak_allocated_mb": 2000.0},
    }

    report = run_release_gate(baseline, candidate, baseline_name="nf4", candidate_name="candidate")

    assert report["passed"] is False
    failed_names = {check["name"] for check in report["checks"] if not check["passed"]}
    assert "repetition_2gram" in failed_names
    assert "max_gzip_ratio" in failed_names


def test_release_gate_passes_near_nf4_candidate():
    baseline = {
        "generation_quality": _quality(
            avg_token_overlap_f1=0.24,
            avg_expected_token_recall=0.40,
            avg_repetition_2gram_rate=0.20,
            avg_repetition_3gram_rate=0.15,
        )
    }
    candidate = {
        "source_generation_quality": _quality(
            avg_token_overlap_f1=0.22,
            avg_expected_token_recall=0.34,
            exact_substring_rate=0.05,
            avg_repetition_2gram_rate=0.25,
            avg_repetition_3gram_rate=0.20,
            avg_semantic_similarity=0.40,
            max_gzip_ratio=2.5,
        ),
        "source_peak": {"peak_allocated_mb": 2500.0},
    }

    report = run_release_gate(baseline, candidate, baseline_name="nf4", candidate_name="candidate")

    assert report["passed"] is True
    assert report["deltas"]["avg_token_overlap_f1"] < 0.0
```

- [ ] **Step 2: Run release gate tests and verify failure**

Run:

```powershell
python -m pytest tests\test_generation_release_gate.py -q
```

Expected: import failure because `examples.qwen_release_gate` does not exist.

- [ ] **Step 3: Create release gate script**

Create `examples/qwen_release_gate.py` with:

```python
"""Compare Project N Qwen generation artifacts against an NF4-style release gate."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_vram_smoke import json_safe_report, score_generation_text

VRAM_LIMIT_MB = 6144.0
F1_RATIO_MIN = 0.90
RECALL_RATIO_MIN = 0.80
SEMANTIC_RATIO_MIN = 0.80
REPETITION_MARGIN = 0.10
MAX_GZIP_RATIO = 4.5


def load_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def extract_generation_quality(report: dict[str, Any], preferred_name: str | None = None) -> dict[str, Any]:
    if isinstance(report.get("source_generation_quality"), dict):
        return dict(report["source_generation_quality"])
    if isinstance(report.get("generation_quality"), dict):
        return dict(report["generation_quality"])
    results = report.get("results")
    if isinstance(results, list):
        candidates = [row for row in results if isinstance(row, dict) and isinstance(row.get("generation_quality"), dict)]
        if preferred_name:
            for row in candidates:
                if row.get("name") == preferred_name:
                    return dict(row["generation_quality"])
        if candidates:
            for row in candidates:
                if "nf4" in str(row.get("name", "")).lower():
                    return dict(row["generation_quality"])
            return dict(candidates[0]["generation_quality"])
    raise ValueError("Could not find generation_quality or source_generation_quality in report.")


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def recompute_missing_loop_metrics(quality: dict[str, Any]) -> dict[str, Any]:
    enriched = dict(quality)
    rows = list(enriched.get("records") or [])
    if not rows:
        return enriched
    for row in rows:
        score = dict(row.get("score") or {})
        if "distinct_1" not in score or "gzip_ratio" not in score:
            score.update(score_generation_text(str(row.get("generated", "")), str(row.get("expected", ""))))
            row["score"] = score
    metric_names = ("distinct_1", "distinct_2", "distinct_3", "gzip_ratio")
    for metric in metric_names:
        values = [float((row.get("score") or {}).get(metric, 0.0)) for row in rows]
        enriched[f"avg_{metric}"] = _mean(values)
    enriched["max_gzip_ratio"] = max(
        [float((row.get("score") or {}).get("gzip_ratio", 0.0)) for row in rows],
        default=0.0,
    )
    return enriched


def extract_peak_allocated_mb(report: dict[str, Any]) -> float | None:
    source_peak = report.get("source_peak")
    if isinstance(source_peak, dict) and source_peak.get("peak_allocated_mb") is not None:
        return float(source_peak["peak_allocated_mb"])
    if report.get("peak_allocated_mb") is not None:
        return float(report["peak_allocated_mb"])
    memory = report.get("memory")
    if isinstance(memory, dict) and memory.get("peak_allocated_mb") is not None:
        return float(memory["peak_allocated_mb"])
    return None


def _check(name: str, candidate: float, threshold: float, passed: bool, direction: str) -> dict[str, Any]:
    return {
        "name": name,
        "candidate": candidate,
        "threshold": threshold,
        "direction": direction,
        "passed": bool(passed),
    }


def run_release_gate(
    baseline_report: dict[str, Any],
    candidate_report: dict[str, Any],
    *,
    baseline_name: str,
    candidate_name: str,
    preferred_baseline_result: str | None = None,
) -> dict[str, Any]:
    baseline_quality = recompute_missing_loop_metrics(
        extract_generation_quality(baseline_report, preferred_name=preferred_baseline_result)
    )
    candidate_quality = recompute_missing_loop_metrics(extract_generation_quality(candidate_report))
    peak_mb = extract_peak_allocated_mb(candidate_report)

    baseline_f1 = float(baseline_quality.get("avg_token_overlap_f1", 0.0))
    baseline_recall = float(baseline_quality.get("avg_expected_token_recall", 0.0))
    baseline_rep2 = float(baseline_quality.get("avg_repetition_2gram_rate", 0.0))
    baseline_rep3 = float(baseline_quality.get("avg_repetition_3gram_rate", 0.0))
    baseline_semantic = float(baseline_quality.get("avg_semantic_similarity", 0.0))

    candidate_f1 = float(candidate_quality.get("avg_token_overlap_f1", 0.0))
    candidate_recall = float(candidate_quality.get("avg_expected_token_recall", 0.0))
    candidate_exact = float(candidate_quality.get("exact_substring_rate", 0.0))
    candidate_rep2 = float(candidate_quality.get("avg_repetition_2gram_rate", 0.0))
    candidate_rep3 = float(candidate_quality.get("avg_repetition_3gram_rate", 0.0))
    candidate_semantic = float(candidate_quality.get("avg_semantic_similarity", 0.0))
    candidate_gzip = float(candidate_quality.get("max_gzip_ratio", 0.0))

    checks = [
        _check("f1", candidate_f1, baseline_f1 * F1_RATIO_MIN, candidate_f1 >= baseline_f1 * F1_RATIO_MIN, ">="),
        _check("recall", candidate_recall, baseline_recall * RECALL_RATIO_MIN, candidate_recall >= baseline_recall * RECALL_RATIO_MIN, ">="),
        _check("exact_nonzero", candidate_exact, 0.0, candidate_exact > 0.0, ">"),
        _check("repetition_2gram", candidate_rep2, baseline_rep2 + REPETITION_MARGIN, candidate_rep2 <= baseline_rep2 + REPETITION_MARGIN, "<="),
        _check("repetition_3gram", candidate_rep3, baseline_rep3 + REPETITION_MARGIN, candidate_rep3 <= baseline_rep3 + REPETITION_MARGIN, "<="),
        _check("max_gzip_ratio", candidate_gzip, MAX_GZIP_RATIO, candidate_gzip <= MAX_GZIP_RATIO, "<="),
    ]
    if baseline_semantic > 0.0:
        checks.append(
            _check(
                "semantic_similarity",
                candidate_semantic,
                baseline_semantic * SEMANTIC_RATIO_MIN,
                candidate_semantic >= baseline_semantic * SEMANTIC_RATIO_MIN,
                ">=",
            )
        )
    if peak_mb is not None:
        checks.append(_check("peak_allocated_mb", peak_mb, VRAM_LIMIT_MB, peak_mb <= VRAM_LIMIT_MB, "<="))

    metric_keys = [
        "exact_substring_rate",
        "avg_token_overlap_f1",
        "avg_expected_token_recall",
        "avg_repetition_2gram_rate",
        "avg_repetition_3gram_rate",
        "avg_semantic_similarity",
        "avg_distinct_1",
        "avg_distinct_2",
        "avg_distinct_3",
        "avg_gzip_ratio",
        "max_gzip_ratio",
    ]
    deltas = {
        key: float(candidate_quality.get(key, 0.0)) - float(baseline_quality.get(key, 0.0))
        for key in metric_keys
    }
    return {
        "mode": "qwen-release-gate",
        "baseline_name": baseline_name,
        "candidate_name": candidate_name,
        "baseline_generation_quality": baseline_quality,
        "candidate_generation_quality": candidate_quality,
        "candidate_peak_allocated_mb": peak_mb,
        "deltas": deltas,
        "checks": checks,
        "passed": all(check["passed"] for check in checks),
    }


def print_gate_report(report: dict[str, Any]) -> None:
    print(f"Release gate: {report['candidate_name']} vs {report['baseline_name']}")
    print(f"Passed: {report['passed']}")
    for check in report["checks"]:
        status = "PASS" if check["passed"] else "FAIL"
        print(
            f"{status:4} {check['name']}: "
            f"{check['candidate']:.6f} {check['direction']} {check['threshold']:.6f}"
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-json", required=True)
    parser.add_argument("--candidate-json", required=True)
    parser.add_argument("--baseline-name", default="nf4")
    parser.add_argument("--candidate-name", default="candidate")
    parser.add_argument("--preferred-baseline-result", default="bitsandbytes-4bit-nf4")
    parser.add_argument("--json-out", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = run_release_gate(
        load_json(args.baseline_json),
        load_json(args.candidate_json),
        baseline_name=args.baseline_name,
        candidate_name=args.candidate_name,
        preferred_baseline_result=args.preferred_baseline_result,
    )
    print_gate_report(report)
    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(json_safe_report(report), indent=2, allow_nan=False), encoding="utf-8")
        print(f"JSON report written to {out_path}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run release gate tests and compile**

Run:

```powershell
python -m pytest tests\test_generation_release_gate.py -q
python -m py_compile examples\qwen_release_gate.py
```

Expected: all release gate tests pass and compile exits with code 0.

- [ ] **Step 5: Commit release gate**

```powershell
git add examples\qwen_release_gate.py tests\test_generation_release_gate.py
git commit -m "feat: add Qwen release gate"
```

---

### Task 4: Add Residual-SVD Adapter Initialization

**Files:**
- Modify: `neuro_symbolic/qwen_surgery.py`
- Modify: `neuro_symbolic/__init__.py`
- Modify: `examples/qwen_adapter_smoke.py`
- Test: `tests/test_residual_svd_adapter_init.py`

- [ ] **Step 1: Write failing residual-SVD tests**

Create `tests/test_residual_svd_adapter_init.py` with:

```python
import torch
import torch.nn as nn

from neuro_symbolic.qwen_surgery import LowRankAdapter, add_low_rank_adapters


class FakeQuantizedLinear(nn.Module):
    def __init__(self, full_weight: torch.Tensor, quant_weight: torch.Tensor):
        super().__init__()
        self.in_features = full_weight.shape[1]
        self.out_features = full_weight.shape[0]
        self.weight = nn.Parameter(full_weight.clone())
        self.bias = None
        self.register_buffer("quant_weight", quant_weight.clone())
        self.register_buffer("gamma", torch.tensor(1.0))

    def quantize_weights(self):
        return self.quant_weight, self.gamma

    def forward(self, x):
        return x @ self.quant_weight.t()


def _adapter_delta(adapter: LowRankAdapter) -> torch.Tensor:
    return (adapter.lora_b.weight @ adapter.lora_a.weight) * adapter.scaling


def test_residual_svd_init_reduces_weight_residual_error():
    torch.manual_seed(7)
    full = torch.randn(6, 5)
    quant = full.round() * 0.25
    base_zero = FakeQuantizedLinear(full, quant)
    base_svd = FakeQuantizedLinear(full, quant)

    zero_adapter = LowRankAdapter(base_zero, rank=3, alpha=6.0, adapter_init="zero")
    svd_adapter = LowRankAdapter(base_svd, rank=3, alpha=6.0, adapter_init="residual_svd")

    residual = full - quant
    zero_error = torch.linalg.norm(residual - _adapter_delta(zero_adapter)).item()
    svd_error = torch.linalg.norm(residual - _adapter_delta(svd_adapter)).item()

    assert svd_error < zero_error
    assert torch.count_nonzero(svd_adapter.lora_b.weight).item() > 0


def test_residual_svd_init_accounts_for_adapter_scaling():
    full = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    quant = torch.tensor([[1.0, -1.0], [0.0, 1.0]])
    adapter = LowRankAdapter(FakeQuantizedLinear(full, quant), rank=2, alpha=4.0, adapter_init="residual_svd")

    delta = _adapter_delta(adapter)

    assert torch.allclose(delta, full - quant, atol=1e-5)


def test_residual_svd_init_rejects_plain_linear_without_quantized_weight():
    layer = nn.Linear(3, 2, bias=False)

    try:
        LowRankAdapter(layer, rank=1, alpha=2.0, adapter_init="residual_svd")
    except ValueError as exc:
        assert "requires a base module with quantize_weights" in str(exc)
    else:
        raise AssertionError("residual_svd should reject plain Linear modules")


def test_add_low_rank_adapters_threads_adapter_init():
    class ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = FakeQuantizedLinear(torch.eye(2), torch.zeros(2, 2))

    model = ToyModel()
    wrapped = add_low_rank_adapters(model, target_modules={"q_proj"}, rank=1, alpha=2.0, adapter_init="residual_svd")

    assert wrapped == 1
    assert isinstance(model.q_proj, LowRankAdapter)
    assert torch.count_nonzero(model.q_proj.lora_b.weight).item() > 0
```

- [ ] **Step 2: Run residual-SVD tests and verify failure**

Run:

```powershell
python -m pytest tests\test_residual_svd_adapter_init.py -q
```

Expected: fail because `LowRankAdapter` has no `adapter_init` argument.

- [ ] **Step 3: Implement adapter init choices**

In `neuro_symbolic/qwen_surgery.py`, add near constants:

```python
ADAPTER_INIT_MODES = ("zero", "residual_svd")
```

Update `LowRankAdapter.__init__(...)` signature:

```python
    def __init__(
        self,
        base: nn.Module,
        *,
        rank: int = 4,
        alpha: float = 8.0,
        use_dora: bool = False,
        use_hgf: bool = False,
        adapter_init: str = "zero",
    ) -> None:
```

After `nn.init.zeros_(self.lora_b.weight)`, add:

```python
        if adapter_init not in ADAPTER_INIT_MODES:
            raise ValueError(f"Unknown adapter_init: {adapter_init}")
        self.adapter_init = adapter_init
        if adapter_init == "residual_svd":
            self._init_residual_svd()
```

Add methods to `LowRankAdapter`:

```python
    def _get_quantized_base_weight(self) -> torch.Tensor:
        if not hasattr(self.base, "quantize_weights"):
            raise ValueError("residual_svd requires a base module with quantize_weights.")
        w_quant, gamma = self.base.quantize_weights()
        return (w_quant * gamma).detach()

    def _init_residual_svd(self) -> None:
        full_weight = getattr(self.base, "weight", None)
        if full_weight is None:
            raise ValueError("residual_svd requires a base module with a full-precision weight parameter.")
        quantized_weight = self._get_quantized_base_weight()
        residual = (full_weight.detach() - quantized_weight).to(device="cpu", dtype=torch.float32)
        max_rank = min(self.rank, residual.shape[0], residual.shape[1])
        if max_rank < 1:
            raise ValueError("residual_svd requires a non-empty residual matrix.")
        u, s, vh = torch.linalg.svd(residual, full_matrices=False)
        u_r = u[:, :max_rank]
        s_r = s[:max_rank]
        vh_r = vh[:max_rank, :]
        sqrt_s = torch.sqrt(torch.clamp(s_r, min=0.0))
        b = u_r * sqrt_s.unsqueeze(0)
        a = sqrt_s.unsqueeze(1) * vh_r / self.scaling
        with torch.no_grad():
            self.lora_a.weight.zero_()
            self.lora_b.weight.zero_()
            self.lora_a.weight[:max_rank, :].copy_(a.to(device=self.lora_a.weight.device, dtype=self.lora_a.weight.dtype))
            self.lora_b.weight[:, :max_rank].copy_(b.to(device=self.lora_b.weight.device, dtype=self.lora_b.weight.dtype))
```

- [ ] **Step 4: Thread adapter init through wrapper and CLI**

Update `add_low_rank_adapters(...)` signature:

```python
    adapter_init: str = "zero",
```

Update wrapper construction:

```python
            setattr(
                parent,
                child_name,
                LowRankAdapter(
                    child,
                    rank=rank,
                    alpha=alpha,
                    use_dora=use_dora,
                    use_hgf=use_hgf,
                    adapter_init=adapter_init,
                ),
            )
```

In `examples/qwen_adapter_smoke.py`, import `ADAPTER_INIT_MODES`. Add parser argument:

```python
    parser.add_argument("--adapter-init", choices=ADAPTER_INIT_MODES, default="zero")
```

Pass `adapter_init=args.adapter_init` into both `add_low_rank_adapters(...)` calls and record:

```python
        "adapter_init": args.adapter_init,
```

For `--adapter-on-packed --adapter-init residual_svd`, use this safe small-first behavior:

```python
    if args.adapter_on_packed and args.adapter_init == "residual_svd":
        raise ValueError("--adapter-init residual_svd is not yet compatible with --adapter-on-packed; initialize before packing in the next task.")
```

This temporary guard lets the pure BitLinear path and unit tests land before changing the packed flow.

In `neuro_symbolic/__init__.py`, export:

```python
    ADAPTER_INIT_MODES,
```

- [ ] **Step 5: Run residual-SVD tests and compile**

Run:

```powershell
python -m pytest tests\test_residual_svd_adapter_init.py -q
python -m py_compile neuro_symbolic\qwen_surgery.py examples\qwen_adapter_smoke.py
```

Expected: residual-SVD tests pass and compile exits with code 0.

- [ ] **Step 6: Commit residual-SVD init for BitLinear path**

```powershell
git add neuro_symbolic\qwen_surgery.py neuro_symbolic\__init__.py examples\qwen_adapter_smoke.py tests\test_residual_svd_adapter_init.py
git commit -m "feat: add residual SVD adapter init"
```

---

### Task 5: Enable Residual-SVD for Adapter-on-Packed

**Files:**
- Modify: `neuro_symbolic/qwen_surgery.py`
- Modify: `examples/qwen_adapter_smoke.py`
- Modify: `tests/test_residual_svd_adapter_init.py`

- [ ] **Step 1: Add failing packed-flow test at helper level**

Append to `tests/test_residual_svd_adapter_init.py`:

```python
from neuro_symbolic.qwen_surgery import AdapterResidualInitState


def test_adapter_residual_state_initializes_after_packing():
    full = torch.tensor([[2.0, -1.0], [0.5, 1.5]])
    quant = torch.tensor([[1.0, -1.0], [0.0, 1.0]])
    state = AdapterResidualInitState(reference_weight=full, quantized_weight=quant)
    packed_like_base = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        packed_like_base.weight.copy_(quant)

    adapter = LowRankAdapter(
        packed_like_base,
        rank=2,
        alpha=4.0,
        adapter_init="residual_svd",
        residual_init_state=state,
    )

    assert torch.allclose(_adapter_delta(adapter), full - quant, atol=1e-5)
```

- [ ] **Step 2: Run packed-flow test and verify failure**

Run:

```powershell
python -m pytest tests\test_residual_svd_adapter_init.py::test_adapter_residual_state_initializes_after_packing -q
```

Expected: import failure for `AdapterResidualInitState`.

- [ ] **Step 3: Add residual init state API**

In `neuro_symbolic/qwen_surgery.py`, add import:

```python
from dataclasses import dataclass
```

Add near constants:

```python
@dataclass(frozen=True)
class AdapterResidualInitState:
    reference_weight: torch.Tensor
    quantized_weight: torch.Tensor
```

Update `LowRankAdapter.__init__(...)` signature:

```python
        residual_init_state: AdapterResidualInitState | None = None,
```

Store it before init:

```python
        self.residual_init_state = residual_init_state
```

Update `_init_residual_svd` so it uses explicit state when present:

```python
        if self.residual_init_state is not None:
            residual = (
                self.residual_init_state.reference_weight.detach()
                - self.residual_init_state.quantized_weight.detach()
            ).to(device="cpu", dtype=torch.float32)
        else:
            full_weight = getattr(self.base, "weight", None)
            if full_weight is None:
                raise ValueError("residual_svd requires a base module with a full-precision weight parameter.")
            quantized_weight = self._get_quantized_base_weight()
            residual = (full_weight.detach() - quantized_weight).to(device="cpu", dtype=torch.float32)
```

Update `add_low_rank_adapters(...)` signature:

```python
    residual_init_states: dict[str, AdapterResidualInitState] | None = None,
```

Inside the wrapping loop, compute:

```python
            residual_state = residual_init_states.get(child_name) if residual_init_states else None
```

Pass:

```python
                    residual_init_state=residual_state,
```

This is enough for the tiny packed qkv path because target child names are unique within each attention/MLP module traversal. If future code needs global uniqueness, use fully qualified module names in a later change.

- [ ] **Step 4: Capture residual states before packing**

In `examples/qwen_adapter_smoke.py`, before `pack_bitlinear_modules(...)`, add:

```python
    residual_init_states = None
    if args.adapter_on_packed and args.adapter_init == "residual_svd":
        from neuro_symbolic.qwen_surgery import AdapterResidualInitState
        residual_init_states = {}
        for parent in model.modules():
            for child_name, child in parent.named_children():
                if child_name in target_modules and hasattr(child, "quantize_weights") and hasattr(child, "weight"):
                    w_quant, gamma = child.quantize_weights()
                    residual_init_states[child_name] = AdapterResidualInitState(
                        reference_weight=child.weight.detach().cpu(),
                        quantized_weight=(w_quant * gamma).detach().cpu(),
                    )
```

Remove the temporary `ValueError` guard from Task 4.

Pass `residual_init_states=residual_init_states` into the primary `add_low_rank_adapters(...)` call. For the save/reload proof, use `adapter_init="zero"` when reconstructing adapters before loading saved adapter weights:

```python
            adapter_init="zero",
```

The saved weights overwrite initialization, so the reload proof should not recompute SVD.

- [ ] **Step 5: Run packed residual tests**

Run:

```powershell
python -m pytest tests\test_residual_svd_adapter_init.py -q
```

Expected: all residual-SVD tests pass.

- [ ] **Step 6: Commit packed residual support**

```powershell
git add neuro_symbolic\qwen_surgery.py examples\qwen_adapter_smoke.py tests\test_residual_svd_adapter_init.py
git commit -m "feat: initialize packed adapters from residual SVD"
```

---

### Task 6: Full Unit Verification

**Files:**
- No code changes expected.

- [ ] **Step 1: Run focused tests**

Run:

```powershell
python -m pytest tests\test_generation_release_gate.py tests\test_decoding_profiles.py tests\test_residual_svd_adapter_init.py -q
```

Expected: all focused tests pass.

- [ ] **Step 2: Run full suite**

Run:

```powershell
python -m pytest tests -q
```

Expected: all tests pass. The current known baseline before this plan was `164 passed, 4 warnings`; the exact number should increase by the new tests.

- [ ] **Step 3: Check git status**

Run:

```powershell
git status --short
```

Expected: only the pre-existing unrelated `M tests/test_qwen_vram_smoke.py` remains. If any plan files or implementation files are unstaged, inspect and commit them before GPU work.

---

### Task 7: Run Post-Hoc Release Gate on Existing Artifacts

**Files:**
- Create JSON artifacts under `artifacts/`.
- No source changes expected unless the gate exposes an extraction bug.

- [ ] **Step 1: Run gate for current adapter-on-packed qkv artifact**

Run:

```powershell
python examples\qwen_release_gate.py `
  --baseline-json artifacts\attention_gate_path_baseline_bf16_nf4_v4.json `
  --candidate-json artifacts\adapter_on_packed_qkv_v4.json `
  --baseline-name bitsandbytes-4bit-nf4 `
  --candidate-name adapter-on-packed-qkv-zero-init `
  --json-out artifacts\release_gate_adapter_on_packed_qkv_v4.json
```

Expected: command exits 0 and prints a failed release gate because the known current candidate trails NF4 and has exact-answer rate `0.0`.

- [ ] **Step 2: Inspect generated JSON**

Run:

```powershell
Get-Content artifacts\release_gate_adapter_on_packed_qkv_v4.json
```

Expected: JSON contains:

- `"mode": "qwen-release-gate"`
- `"passed": false`
- failed `exact_nonzero`
- candidate and baseline generation-quality sections

- [ ] **Step 3: Commit post-hoc gate artifact**

```powershell
git add artifacts\release_gate_adapter_on_packed_qkv_v4.json
git commit -m "docs: record qkv release gate baseline"
```

---

### Task 8: Tiny GPU Smoke for Residual-SVD Adapter-on-Packed

**Files:**
- Create JSON artifacts under `artifacts/`.
- No source changes expected unless the tiny run exposes a bug.

- [ ] **Step 1: Run 4-step residual-SVD smoke**

Run:

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-on-packed `
  --packed-bits 2 `
  --adapter-init residual_svd `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 4 `
  --eval-checkpoint-every 4 `
  --train-batches 4 `
  --eval-batches 2 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 2 `
  --generation-split test `
  --generation-records 2 `
  --max-new-tokens 16 `
  --checkpoint-max-new-tokens 16 `
  --decoding-profile greedy `
  --adapter-save-out artifacts\adapter_on_packed_qkv_residual_svd_smoke_adapter.pt `
  --json-out artifacts\adapter_on_packed_qkv_residual_svd_smoke_v4.json
```

Expected:

- exits 0
- report contains `"adapter_init": "residual_svd"`
- report contains `"adapter_on_packed": true`
- adapter save/reload delta is finite and small
- peak allocated VRAM is below 6144 MB

- [ ] **Step 2: Run release gate for tiny residual-SVD smoke**

Run:

```powershell
python examples\qwen_release_gate.py `
  --baseline-json artifacts\attention_gate_path_baseline_bf16_nf4_v4.json `
  --candidate-json artifacts\adapter_on_packed_qkv_residual_svd_smoke_v4.json `
  --baseline-name bitsandbytes-4bit-nf4 `
  --candidate-name adapter-on-packed-qkv-residual-svd-smoke `
  --json-out artifacts\release_gate_adapter_on_packed_qkv_residual_svd_smoke_v4.json
```

Expected: command exits 0. Gate may fail because the run is tiny; record the deltas honestly.

- [ ] **Step 3: Optionally run no-repeat tiny generation only if the greedy smoke works**

Run:

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-on-packed `
  --packed-bits 2 `
  --adapter-init residual_svd `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 4 `
  --eval-checkpoint-every 4 `
  --train-batches 4 `
  --eval-batches 2 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 2 `
  --generation-split test `
  --generation-records 2 `
  --max-new-tokens 16 `
  --checkpoint-max-new-tokens 16 `
  --decoding-profile no_repeat `
  --json-out artifacts\adapter_on_packed_qkv_residual_svd_smoke_no_repeat_v4.json
```

Expected: exits 0 and reports lower or equal repetition metrics than greedy on the same tiny generation count.

- [ ] **Step 4: Commit smoke artifacts**

```powershell
git add artifacts\adapter_on_packed_qkv_residual_svd_smoke_v4.json artifacts\release_gate_adapter_on_packed_qkv_residual_svd_smoke_v4.json
git commit -m "docs: record residual SVD packed smoke"
```

If the no-repeat artifact was run and is useful, include it in the same commit:

```powershell
git add artifacts\adapter_on_packed_qkv_residual_svd_smoke_no_repeat_v4.json
git commit --amend --no-edit
```

---

### Task 9: Decide Whether to Promote to 112-Step Run

**Files:**
- Create: `docs/qwen_small_first_release_gate_residual_svd_2026-06-29.md`

- [ ] **Step 1: Extract measured values for the evidence summary**

Run:

```powershell
python -c "import json; p='artifacts/release_gate_adapter_on_packed_qkv_residual_svd_smoke_v4.json'; r=json.load(open(p, encoding='utf-8')); q=r['candidate_generation_quality']; print('passed', r['passed']); print('failed', [c['name'] for c in r['checks'] if not c['passed']]); print('f1', q.get('avg_token_overlap_f1')); print('recall', q.get('avg_expected_token_recall')); print('exact', q.get('exact_substring_rate')); print('rep2', q.get('avg_repetition_2gram_rate')); print('rep3', q.get('avg_repetition_3gram_rate')); print('gzip', q.get('max_gzip_ratio')); print('semantic', q.get('avg_semantic_similarity')); print('peak', r.get('candidate_peak_allocated_mb'))"
```

Expected: prints concrete measured values from the tiny residual-SVD release
gate artifact.

- [ ] **Step 2: Write evidence summary**

Use `apply_patch` to create `docs/qwen_small_first_release_gate_residual_svd_2026-06-29.md`.
The document must contain these sections:

- `# Qwen Small-First Release Gate and Residual-SVD Result - 2026-06-29`
- `## Question`: state that the run tests whether a tiny residual-SVD
  adapter-on-packed qkv smoke justifies a longer 112-step run.
- `## Artifacts`: list `artifacts/release_gate_adapter_on_packed_qkv_v4.json`,
  `artifacts/adapter_on_packed_qkv_residual_svd_smoke_v4.json`, and
  `artifacts/release_gate_adapter_on_packed_qkv_residual_svd_smoke_v4.json`.
- `## Result`: include a markdown table with the exact values printed in Step 1
  for gate pass/fail, failed checks, F1, recall, exact-answer rate, repetition-2,
  repetition-3, max gzip ratio, semantic similarity, and peak allocated VRAM.
- `## Decision`: include exactly one of the following decision sentences:

- Promote residual-SVD to the 112-step qkv adapter-on-packed comparison.
- Keep residual-SVD as mechanically valid but do not promote because the tiny smoke did not improve release-gate deltas.
- Switch next to Extra RMSNorm plus gradual quantization because residual-SVD did not help.

Before committing, verify the document has no marker strings:

```powershell
rg -n "MEASURED[_]|TB[D]|TO[D]O|FIXM[E]" docs\qwen_small_first_release_gate_residual_svd_2026-06-29.md
```

Expected: no output and exit code 1.

- [ ] **Step 3: Commit the decision doc**

```powershell
git add docs\qwen_small_first_release_gate_residual_svd_2026-06-29.md
git commit -m "docs: decide residual SVD promotion"
```

- [ ] **Step 4: If promoted, run 112-step residual-SVD comparison**

Run only if the decision doc says to promote:

```powershell
python examples\qwen_adapter_smoke.py `
  --corpus-jsonl benchmarks\qwen_eval_corpus_v4.jsonl `
  --adapter-on-packed `
  --packed-bits 2 `
  --adapter-init residual_svd `
  --adapter-rank 8 `
  --adapter-alpha 16 `
  --adapter-lr 5e-5 `
  --steps 112 `
  --eval-checkpoint-every 28 `
  --exclude-start-layers 2 `
  --exclude-end-layers 2 `
  --target-family qkv `
  --train-objective mixed-lm-qa-sft `
  --mixed-qa-ratio 0.67 `
  --distill-weight 0.1 `
  --distill-temperature 2 `
  --distill-teacher-mode cached-lambda0 `
  --distill-token-mode context `
  --checkpoint-selection generation `
  --checkpoint-generation-split validation `
  --checkpoint-generation-records 20 `
  --generation-split test `
  --generation-records 28 `
  --max-new-tokens 32 `
  --checkpoint-max-new-tokens 32 `
  --min-generation-score-to-continue 0.05 `
  --decoding-profile greedy `
  --adapter-save-out artifacts\adapter_on_packed_qkv_residual_svd_v4_adapter.pt `
  --json-out artifacts\adapter_on_packed_qkv_residual_svd_v4.json
```

Expected: exits 0 or stops early through the existing generation gate. Record either result honestly.

---

## Final Verification

- [ ] **Run full tests**

```powershell
python -m pytest tests -q
```

Expected: all tests pass.

- [ ] **Compile touched scripts**

```powershell
python -m py_compile examples\qwen_vram_smoke.py examples\qwen_adapter_smoke.py examples\qwen_baseline_compare.py examples\qwen_release_gate.py neuro_symbolic\qwen_surgery.py
```

Expected: exits with code 0.

- [ ] **Inspect status**

```powershell
git status --short
```

Expected: no uncommitted implementation/doc/artifact changes from this plan. The unrelated `M tests/test_qwen_vram_smoke.py` may still be present.

---

## Plan Self-Review

Spec coverage:

- Deterministic generation metrics are covered in Task 1.
- Decoding profiles are covered in Task 2.
- Post-hoc release gate is covered in Task 3 and Task 7.
- Residual-SVD adapter initialization is covered in Task 4 and Task 5.
- Small-first GPU smoke is covered in Task 8.
- Promotion decision and no-release-quality guardrails are covered in Task 9.
- Full verification is covered in Task 6 and Final Verification.

Scope check:

- The plan intentionally stops before Tequila, LoTA-QAF, relational attention distillation, and long training unless the tiny smoke justifies promotion.
- The plan avoids touching the already dirty `tests/test_qwen_vram_smoke.py`.

Type consistency:

- `adapter_init`, `residual_svd`, `decoding_profile`, `source_generation_quality`, and `generation_quality` names are consistent across tasks.
- New helper names are introduced before later tasks depend on them.
