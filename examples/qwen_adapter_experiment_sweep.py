"""
Compatibility entry point for targeted Qwen adapter experiment sweeps.

The implementation lives in qwen_adapter_rank_sweep.py.  This wrapper keeps
the design-doc command stable without duplicating sweep logic.
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.qwen_adapter_rank_sweep import build_parser, main, run_rank_sweep

__all__ = ["build_parser", "main", "run_rank_sweep"]


if __name__ == "__main__":
    main()
