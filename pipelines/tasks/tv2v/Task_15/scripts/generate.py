#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline import TaskPipeline


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be zero or greater")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 15 DAVIS background-replacement samples"
    )
    parser.add_argument("--raw-archive", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--num-samples", type=positive_int)
    parser.add_argument(
        "--sample-index", dest="sample_indices", type=nonnegative_int,
        action="append", default=[],
    )
    parser.add_argument("--publish-s3-uri")
    parser.add_argument("--expected-commit")
    args = parser.parse_args()
    if args.num_samples is not None and args.sample_indices:
        parser.error("--num-samples and --sample-index are mutually exclusive")
    values = {key: value for key, value in vars(args).items() if value is not None}
    outputs = TaskPipeline(values).run()
    print(f"Generated and validated {len(outputs)} sample(s)")
    for output in outputs:
        print(output)


if __name__ == "__main__":
    main()
