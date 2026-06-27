"""
Sweep adapter ranks, learning rates, and target projection families on the
compressed Qwen path.  Compare held-out generation quality, validation
recovery, trainable parameters, and peak VRAM across all combinations.

All runs use the same defaults as qwen_adapter_smoke.py so results are
directly comparable to prior single-run measurements.

Baseline to beat (4-bit NF4, same GPU, commit caa094a):
  Held-out token F1 : 0.1679
  Peak VRAM         : 967.23 MB
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_adapter_smoke import build_parser as _build_adapter_parser, run_adapter_smoke
from examples.qwen_vram_smoke import json_safe_report


_DEFAULT_RANKS = [4, 8, 16]
_DEFAULT_LRS: list[float] = []    # empty: single run at args.adapter_lr (5e-4)
_DEFAULT_FAMILIES: list[str] = [] # empty: single run at args.target_family (attention_gate)

# Target to beat: 4-bit NF4 baseline run recorded in commit caa094a.
NF4_BASELINE = {"held_out_token_f1": 0.1679, "peak_allocated_mb": 967.23}


def _run_args(
    base_args: argparse.Namespace,
    *,
    rank: int,
    lr: float | None = None,
    family: str | None = None,
    json_out: str | None = None,
) -> argparse.Namespace:
    """Clone base_args with per-cell overrides for rank, lr, and family."""
    args = copy.copy(base_args)
    args.adapter_rank = rank
    args.adapter_alpha = float(rank * 2)  # keep effective scaling = 2 regardless of rank
    if lr is not None:
        args.adapter_lr = lr
    if family is not None:
        args.target_family = family
    args.adapter_save_out = None  # never do save/reload inside the sweep
    if json_out:
        label = f"_r{rank}"
        if lr is not None:
            label += f"_lr{lr:.0e}".replace("-0", "-")
        if family is not None:
            label += f"_{family}"
        stem = Path(json_out).stem
        args.json_out = str(Path(json_out).parent / f"{stem}{label}.json")
    else:
        args.json_out = None
    return args


def _extract_sweep_row(
    report: dict,
    *,
    rank: int,
    lr: float | None = None,
    family: str | None = None,
) -> dict:
    """Pull key metrics from a single run report."""
    best = report.get("training", {}).get("best_eval_checkpoint") or {}
    source_gen = report.get("source_generation_quality") or {}
    adapter_params = int(report.get("trainable_adapter_parameters", 0))
    peak_mb = (report.get("source_peak") or {}).get("peak_allocated_mb")
    f1 = round(float(source_gen.get("avg_token_overlap_f1", 0.0)), 4)
    row: dict = {
        "rank": rank,
        "adapter_params": adapter_params,
        "best_val_recovery_pct": round(
            float(best.get("recovered_zero_shot_regression_fraction", 0.0)) * 100, 2
        ),
        "best_generation_score": round(float(best.get("generation_selection_score", 0.0)), 4),
        "held_out_token_f1": f1,
        "held_out_expected_token_recall": round(
            float(source_gen.get("avg_expected_token_recall", 0.0)), 4
        ),
        "peak_allocated_mb": peak_mb,
        "beats_nf4_f1": f1 >= NF4_BASELINE["held_out_token_f1"],
    }
    if lr is not None:
        row["lr"] = lr
    if family is not None:
        row["target_family"] = family
    return row


def _print_sweep_table(rows: list[dict]) -> None:
    if not rows:
        return
    has_lr = any("lr" in r for r in rows)
    has_family = any("target_family" in r for r in rows)
    headers: list[str] = []
    if has_family:
        headers.append("target_family")
    headers.append("rank")
    if has_lr:
        headers.append("lr")
    headers += [
        "adapter_params", "best_val_recovery_pct", "best_generation_score",
        "held_out_token_f1", "peak_allocated_mb", "beats_nf4_f1",
    ]
    col_w = max(max(len(h) for h in headers), 12) + 2
    header_line = "  ".join(h.ljust(col_w) for h in headers)
    width = len(header_line)
    print("\n" + "=" * width)
    print(f"SWEEP RESULTS  (NF4 target: F1 >= {NF4_BASELINE['held_out_token_f1']}, "
          f"VRAM <= {NF4_BASELINE['peak_allocated_mb']} MB)")
    print("=" * width)
    print(header_line)
    print("-" * width)
    for row in rows:
        print("  ".join(str(row.get(h, "")).ljust(col_w) for h in headers))
    print("=" * width + "\n")


def run_rank_sweep(args: argparse.Namespace) -> dict:
    ranks = sorted(set(args.ranks))
    lrs: list[float | None] = sorted(set(args.lrs)) if args.lrs else [None]
    families: list[str | None] = list(dict.fromkeys(args.families)) if args.families else [None]

    rows: list[dict] = []
    per_run_reports: dict[str, dict] = {}

    for family in families:
        for lr in lrs:
            for rank in ranks:
                label_parts = [f"rank={rank}"]
                if lr is not None:
                    label_parts.append(f"lr={lr:.0e}")
                if family is not None:
                    label_parts.append(f"family={family}")
                label = "  ".join(label_parts)
                key = "_".join(str(p) for p in [rank, lr, family] if p is not None)

                print(f"\n{'=' * 60}")
                print(f"SWEEP RUN: {label}")
                print(f"{'=' * 60}\n")

                run_args = _run_args(
                    args,
                    rank=rank,
                    lr=lr,
                    family=family,
                    json_out=args.json_out,
                )
                try:
                    report = run_adapter_smoke(run_args)
                except Exception as exc:
                    print(f"  {label} FAILED: {exc}")
                    report = {"label": label, "status": "error", "error": str(exc)}

                if run_args.json_out:
                    out_path = Path(run_args.json_out)
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_text(
                        json.dumps(json_safe_report(report), indent=2, allow_nan=False),
                        encoding="utf-8",
                    )
                    print(f"  JSON written to {run_args.json_out}")

                per_run_reports[key] = report
                if report.get("status") != "error":
                    rows.append(_extract_sweep_row(report, rank=rank, lr=lr, family=family))

    _print_sweep_table(rows)

    return {
        "mode": "qwen-adapter-rank-sweep",
        "ranks": ranks,
        "lrs": [lr for lr in lrs if lr is not None],
        "families": [f for f in families if f is not None],
        "nf4_baseline": NF4_BASELINE,
        "rows": rows,
        "per_run": {k: json_safe_report(v) for k, v in per_run_reports.items()},
    }


def build_parser() -> argparse.ArgumentParser:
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
        "--lrs",
        nargs="+",
        type=float,
        default=_DEFAULT_LRS,
        help=(
            "Learning rates to sweep. If empty, runs once at --adapter-lr default (5e-4). "
            "Example: --lrs 2e-4 5e-5"
        ),
    )
    parser.add_argument(
        "--families",
        nargs="+",
        default=_DEFAULT_FAMILIES,
        help=(
            "Projection families to sweep. If empty, runs once at --target-family default "
            "(attention_gate). Example: --families qkv attention attention_gate"
        ),
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Base path for per-run JSON outputs. Label suffix appended automatically.",
    )
    parser.add_argument(
        "--summary-json-out",
        default=None,
        help="Path to write the overall sweep summary JSON.",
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
