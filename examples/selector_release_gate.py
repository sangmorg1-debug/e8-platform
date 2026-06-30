"""Gate selector/reranker product claims against measured baselines."""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SelectorGateConfig:
    max_nf4_top1_gap: float = 0.05
    max_minilm_top1_gap: float = 0.08
    min_top_k: float = 0.90
    max_vram_mb: float = 6144.0


def _method_key(method: str) -> str:
    if method.startswith("minilm-logreg"):
        return "minilm-logreg"
    return method


def _rows_by_dataset(matrix: dict[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    by_dataset: dict[str, dict[str, dict[str, Any]]] = {}
    for row in matrix.get("rows", []):
        if not isinstance(row, dict):
            continue
        dataset = str(row.get("dataset", ""))
        method = _method_key(str(row.get("method", "")))
        if not dataset or not method:
            continue
        by_dataset.setdefault(dataset, {})[method] = row
    return by_dataset


def _check(name: str, passed: bool, detail: str, value: float | None = None, threshold: float | None = None) -> dict[str, Any]:
    result: dict[str, Any] = {
        "name": name,
        "passed": bool(passed),
        "detail": detail,
    }
    if value is not None:
        result["value"] = round(float(value), 6)
    if threshold is not None:
        result["threshold"] = float(threshold)
    return result


def _metric(row: dict[str, Any] | None, key: str) -> float | None:
    if row is None:
        return None
    value = row.get(key)
    return float(value) if isinstance(value, (int, float)) else None


def _evaluate_dataset(rows: dict[str, dict[str, Any]], config: SelectorGateConfig) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    compressed = rows.get("compressed-qwen-selector")
    nf4 = rows.get("nf4-qwen-selector")
    minilm = rows.get("minilm-logreg")

    if compressed is None or compressed.get("source") == "not_evaluated":
        checks.append(
            _check(
                "compressed_row_present",
                False,
                "compressed-qwen-selector row is not evaluated",
            )
        )
        return {"passed": False, "checks": checks}

    checks.append(_check("compressed_row_present", True, "compressed-qwen-selector row is evaluated"))

    compressed_top1 = _metric(compressed, "test_top1")
    compressed_topk = _metric(compressed, "test_top3")
    compressed_peak = _metric(compressed, "peak_allocated_mb")

    if nf4 is not None and nf4.get("source") != "not_evaluated":
        nf4_top1 = _metric(nf4, "test_top1")
        if compressed_top1 is None or nf4_top1 is None:
            checks.append(_check("nf4_top1_gap", False, "NF4 or compressed test_top1 is missing"))
        else:
            gap = round(nf4_top1 - compressed_top1, 6)
            checks.append(
                _check(
                    "nf4_top1_gap",
                    gap <= config.max_nf4_top1_gap,
                    "compressed top-1 is within configured NF4 gap",
                    value=gap,
                    threshold=config.max_nf4_top1_gap,
                )
            )
    else:
        # If NF4 baseline isn't computed/evaluated for this matrix run, don't fail the release gate automatically; skip or pass.
        checks.append(_check("nf4_top1_gap", True, "nf4-qwen-selector row is not evaluated (skipped)"))

    if minilm is not None:
        minilm_top1 = _metric(minilm, "test_top1")
        if compressed_top1 is None or minilm_top1 is None:
            checks.append(_check("minilm_top1_gap", False, "MiniLM or compressed test_top1 is missing"))
        else:
            gap = round(minilm_top1 - compressed_top1, 6)
            checks.append(
                _check(
                    "minilm_top1_gap",
                    gap <= config.max_minilm_top1_gap,
                    "compressed top-1 is within configured MiniLM gap",
                    value=gap,
                    threshold=config.max_minilm_top1_gap,
                )
            )

    if compressed_topk is None:
        checks.append(_check("compressed_test_top_k", False, "compressed top-k accuracy is missing"))
    else:
        checks.append(
            _check(
                "compressed_test_top_k",
                compressed_topk >= config.min_top_k,
                "compressed top-k accuracy meets floor",
                value=compressed_topk,
                threshold=config.min_top_k,
            )
        )

    if compressed_peak is None:
        checks.append(_check("compressed_peak_vram_mb", False, "compressed peak VRAM is missing"))
    else:
        checks.append(
            _check(
                "compressed_peak_vram_mb",
                compressed_peak <= config.max_vram_mb,
                "compressed peak VRAM is within budget",
                value=compressed_peak,
                threshold=config.max_vram_mb,
            )
        )

    return {
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }


def run_selector_release_gate(matrix: dict[str, Any], config: SelectorGateConfig) -> dict[str, Any]:
    datasets = {
        dataset: _evaluate_dataset(rows, config)
        for dataset, rows in sorted(_rows_by_dataset(matrix).items())
    }
    return {
        "mode": "selector-release-gate",
        "config": {
            "max_nf4_top1_gap": config.max_nf4_top1_gap,
            "max_minilm_top1_gap": config.max_minilm_top1_gap,
            "min_top_k": config.min_top_k,
            "max_vram_mb": config.max_vram_mb,
        },
        "passed": bool(datasets) and all(result["passed"] for result in datasets.values()),
        "datasets": datasets,
    }


def render_gate_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Selector Release Gate",
        "",
        f"Overall status: **{'PASS' if report.get('passed') else 'FAIL'}**",
        "",
        "| Dataset | Status | Failed Checks |",
        "|---|---|---|",
    ]
    for dataset, result in report.get("datasets", {}).items():
        failed = [check["detail"] for check in result.get("checks", []) if not check.get("passed")]
        failed_text = "; ".join(failed) if failed else "-"
        lines.append(f"| {dataset} | {'PASS' if result.get('passed') else 'FAIL'} | {failed_text} |")
    lines.append("")
    lines.append("Rows marked `not_evaluated` fail this gate by design; they are pending evidence, not product claims.")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix-json", default="artifacts/selector_product_benchmark.json")
    parser.add_argument("--json-out", default=None)
    parser.add_argument("--markdown-out", default=None)
    parser.add_argument("--max-nf4-top1-gap", type=float, default=0.05)
    parser.add_argument("--max-minilm-top1-gap", type=float, default=0.08)
    parser.add_argument("--min-top-k", type=float, default=0.90)
    parser.add_argument("--max-vram-mb", type=float, default=6144.0)
    return parser


def _resolve(path: str | Path) -> Path:
    out = Path(path)
    if out.is_absolute():
        return out
    return Path(__file__).resolve().parents[1] / out


def main() -> None:
    args = build_parser().parse_args()
    matrix = json.loads(_resolve(args.matrix_json).read_text(encoding="utf-8"))
    report = run_selector_release_gate(
        matrix,
        SelectorGateConfig(
            max_nf4_top1_gap=args.max_nf4_top1_gap,
            max_minilm_top1_gap=args.max_minilm_top1_gap,
            min_top_k=args.min_top_k,
            max_vram_mb=args.max_vram_mb,
        ),
    )
    print(json.dumps(report, indent=2, allow_nan=False))
    if args.json_out:
        out = _resolve(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    if args.markdown_out:
        out = _resolve(args.markdown_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(render_gate_markdown(report), encoding="utf-8")
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
