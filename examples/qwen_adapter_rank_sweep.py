"""
Sweep adapter ranks [4, 8, 16] on the compressed Qwen attention_gate target and
compare held-out generation quality, validation recovery, trainable parameters,
and peak VRAM.

All runs use the same defaults as qwen_adapter_smoke.py so results are directly
comparable to the prior r4 result.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_adapter_smoke import build_parser as _build_adapter_parser, run_adapter_smoke
from examples.qwen_vram_smoke import json_safe_report


_DEFAULT_RANKS = [4, 8, 16]


def _rank_run_args(base_args: argparse.Namespace, rank: int, json_out: str | None) -> argparse.Namespace:
    """Clone base_args with rank-specific overrides."""
    import copy
    args = copy.copy(base_args)
    args.adapter_rank = rank
    args.adapter_alpha = float(rank * 2)  # keep scaling = 2 regardless of rank
    if json_out:
        stem = Path(json_out).stem
        args.json_out = str(Path(json_out).parent / f"{stem}_r{rank}.json")
    else:
        args.json_out = None
    # never do save/reload inside sweep (handled at sweep level)
    args.adapter_save_out = None
    return args


def _extract_sweep_row(rank: int, report: dict) -> dict:
    """Pull key metrics out of a single rank run report."""
    best = report.get("training", {}).get("best_eval_checkpoint") or {}
    source = report.get("source_adapter_lambda1") or {}
    quality = report.get("quality") or {}
    source_gen = report.get("source_generation_quality") or {}
    adapter_params = int(report.get("trainable_adapter_parameters", 0))
    peak_mb = (report.get("source_peak") or {}).get("peak_allocated_mb")
    return {
        "rank": rank,
        "adapter_params": adapter_params,
        "best_checkpoint_step": best.get("step"),
        "best_val_recovery_pct": round(float(best.get("recovered_zero_shot_regression_fraction", 0.0)) * 100, 2),
        "best_generation_score": round(float(best.get("generation_selection_score", 0.0)), 4),
        "source_loss": round(float(source.get("loss", 0.0)), 4),
        "source_recovery_pct": round(float(quality.get("recovered_zero_shot_regression_fraction", 0.0)) * 100, 2),
        "held_out_token_f1": round(float(source_gen.get("avg_token_overlap_f1", 0.0)), 4),
        "held_out_expected_token_recall": round(float(source_gen.get("avg_expected_token_recall", 0.0)), 4),
        "peak_allocated_mb": peak_mb,
    }


def _print_sweep_table(rows: list[dict]) -> None:
    headers = [
        "rank", "adapter_params", "best_val_recovery_pct", "best_generation_score",
        "held_out_token_f1", "peak_allocated_mb",
    ]
    col_w = max(len(h) for h in headers) + 2
    header_line = "  ".join(h.ljust(col_w) for h in headers)
    print("\n" + "=" * len(header_line))
    print("RANK SWEEP RESULTS")
    print("=" * len(header_line))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(str(row.get(h, "")).ljust(col_w) for h in headers))
    print("=" * len(header_line) + "\n")


def run_rank_sweep(args: argparse.Namespace) -> dict:
    ranks = sorted(set(args.ranks))
    rows = []
    per_rank_reports = {}

    for rank in ranks:
        print(f"\n{'=' * 60}")
        print(f"RANK SWEEP: running rank={rank}")
        print(f"{'=' * 60}\n")

        run_args = _rank_run_args(args, rank, args.json_out)
        try:
            report = run_adapter_smoke(run_args)
        except Exception as exc:
            print(f"  rank={rank} FAILED: {exc}")
            report = {"rank": rank, "status": "error", "error": str(exc)}

        if run_args.json_out:
            out_path = Path(run_args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(
                json.dumps(json_safe_report(report), indent=2, allow_nan=False),
                encoding="utf-8",
            )
            print(f"  JSON report written to {run_args.json_out}")

        per_rank_reports[rank] = report
        if report.get("status") != "error":
            rows.append(_extract_sweep_row(rank, report))

    _print_sweep_table(rows)

    sweep_report = {
        "mode": "qwen-adapter-rank-sweep",
        "ranks": ranks,
        "rows": rows,
        "per_rank": {str(k): json_safe_report(v) for k, v in per_rank_reports.items()},
    }
    return sweep_report


def build_parser() -> argparse.ArgumentParser:
    # Start from the adapter smoke parser to inherit all shared flags
    parent = _build_adapter_parser()
    parser = argparse.ArgumentParser(
        description=__doc__,
        parents=[parent],
        conflict_handler="resolve",
    )
    parser.add_argument(
        "--ranks",
        nargs="+",
        type=int,
        default=_DEFAULT_RANKS,
        help="Adapter ranks to sweep (default: 4 8 16).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Base path for per-rank JSON outputs (e.g. artifacts/sweep.json -> sweep_r4.json, sweep_r8.json, ...).",
    )
    parser.add_argument(
        "--summary-json-out",
        default=None,
        help="Path to write the sweep summary JSON.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sweep = run_rank_sweep(args)
    if args.summary_json_out:
        out_path = Path(args.summary_json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(json_safe_report(sweep), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"Sweep summary written to {args.summary_json_out}")


if __name__ == "__main__":
    main()
