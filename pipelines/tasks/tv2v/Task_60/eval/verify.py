#!/usr/bin/env python3
"""Validate one Task_60 sample or every sample below a generated dataset root."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import DATASET_DIRECTORY
from src.pipeline.pipeline import validate_task_sample


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, help="One canonical sample directory.")
    parser.add_argument("--output-root", type=Path, help="Root passed to scripts/generate.py.")
    parser.add_argument(
        "--expected-commit",
        required=True,
        help="Exact producing commit required by Metadata 1.2.",
    )
    args = parser.parse_args()
    if bool(args.sample) == bool(args.output_root):
        parser.error("provide exactly one of --sample or --output-root")
    samples = [args.sample] if args.sample else sorted((args.output_root / DATASET_DIRECTORY).glob(f"{DATASET_DIRECTORY}_*"))
    if not samples:
        raise SystemExit("no samples found")
    failures = 0
    for sample in samples:
        try:
            validate_task_sample(sample, expected_commit=args.expected_commit)
        except Exception as exc:  # concise CLI audit output
            failures += 1
            print(f"FAIL {sample}: {exc}")
        else:
            print(f"PASS {sample}")
    if failures:
        raise SystemExit(f"{failures}/{len(samples)} samples failed")


if __name__ == "__main__":
    main()
