#!/usr/bin/env python3
"""Generate Task 117 samples after the complete privacy checkpoint is recorded."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import PipelineConfig, TaskPipeline


def positive_int(value: str) -> int:
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return result


def candidate_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be comma-separated positive integers") from error
    if not result or any(item <= 0 for item in result) or len(set(result)) != len(result):
        raise argparse.ArgumentTypeError("indices must be positive and unique")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--privacy-log", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument(
        "--candidate-indices", type=candidate_indices,
        help="Comma-separated 1-based approved candidate indices for representative validation",
    )
    parser.add_argument("--sequence", dest="sequence_filter", choices=("corridor4", "room1", "slides2"))
    args = parser.parse_args()
    outputs = TaskPipeline(PipelineConfig(**vars(args))).run()
    print(f"done: generated/validated {len(outputs)} sample(s)")


if __name__ == "__main__":
    main()
