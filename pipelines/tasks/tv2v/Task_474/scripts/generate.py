#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import resolve_clean_commit
from src.pipeline import (
    Task474Pipeline,
    config,
)


def positive_integer(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task_474 samples"
    )
    parser.add_argument("--source-root", type=Path, default=config.DEFAULT_SOURCE_ROOT)
    parser.add_argument("--output-root", type=Path, default=config.DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--selection", type=Path, default=config.DEFAULT_SELECTION)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--num-samples", type=positive_integer)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    pipeline = Task474Pipeline(
        source_root=args.source_root,
        output_root=args.output_root,
        selection_path=args.selection,
        raw_inventory_path=args.raw_inventory,
        num_samples=args.num_samples,
    )
    result = (
        pipeline.dry_run()
        if args.dry_run
        else pipeline.run(commit=resolve_clean_commit(REPOSITORY_ROOT))
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
