#!/usr/bin/env python3
"""Generate canonical Task 417 samples from a frozen source selection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core import assert_clean_worktree
from src.sample import build_sample, validate_existing_sample
from src.source import load_selection


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-dirty-pilot", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.pipeline_commit):
        raise ValueError("--pipeline-commit must be full lowercase 40-hex")
    if not args.allow_dirty_pilot:
        assert_clean_worktree(REPOSITORY_ROOT)
    items = load_selection(args.selection)
    if args.num_samples is not None:
        if args.num_samples < 0:
            raise ValueError("--num-samples must be non-negative")
        items = items[: args.num_samples]
    results = []
    for item in items:
        existing = args.output_root / item.sample_id
        if args.resume and existing.is_dir():
            results.append(
                validate_existing_sample(
                    item,
                    sample_dir=existing,
                    pipeline_commit=args.pipeline_commit,
                )
            )
            continue
        results.append(
            build_sample(
                item,
                raw_root=args.raw_root,
                output_root=args.output_root,
                pipeline_commit=args.pipeline_commit,
            )
        )
    print(json.dumps({"schema": "task417.generation.v1", "results": results}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
