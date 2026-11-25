#!/usr/bin/env python3
"""Build the deterministic extracted-MARS recording/window inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.candidates import discover_recordings  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--allow-census-drift", action="store_true")
    args = parser.parse_args()
    _, inventory = discover_recordings(
        args.raw_root,
        enforce_counts=not args.allow_census_drift,
    )
    text = json.dumps(inventory, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output}")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    else:
        print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
