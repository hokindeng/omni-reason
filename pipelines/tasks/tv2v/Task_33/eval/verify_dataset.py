#!/usr/bin/env python3
"""Verify strict Task 33 packages and their language-to-order invariants."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.vector import PipelineError, verify_dataset


def sample_indices(value: str) -> tuple[int, ...]:
    try:
        values = tuple(int(item) for item in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a comma-separated integer list") from exc
    if not values or tuple(sorted(set(values))) != values or values[0] < 0:
        raise argparse.ArgumentTypeError("must be unique, sorted non-negative integers")
    return values


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify Task 33 VECTOR video reordering samples.")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--expected-commit",
        required=True,
        help="full lowercase Git SHA recorded in every Metadata 1.2 pipeline.commit",
    )
    parser.add_argument(
        "--expected-sample-indices",
        type=sample_indices,
        default=None,
        help="allow an explicit sorted Gate B risk subset; Full defaults to continuous first-N IDs",
    )
    args = parser.parse_args()
    try:
        summary = verify_dataset(
            args.dataset_root,
            expected_commit=args.expected_commit,
            expected_sample_indices=args.expected_sample_indices,
        )
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
