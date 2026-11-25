#!/usr/bin/env python3
"""Standard local-only command-line entry point for the Task 20 VSCrowd pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline.config import DATASET_DIRECTORY
from src.pipeline.pipeline import generate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert deterministic VSCrowd JPEG-frame and track pairs into four-file V2V samples."
    )
    parser.add_argument(
        "--raw-root",
        type=Path,
        required=True,
        help="Directory containing videos/<sequence>/*.jpg and annotations/<sequence>.txt; no data is downloaded.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help=f"Local parent directory for {DATASET_DIRECTORY}/; this command never uploads to S3.",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples",
        type=int,
        help="Generate only the first N deterministic candidates. Existing valid candidates count toward N and are skipped.",
    )
    selection.add_argument(
        "--sequence-id",
        action="append",
        dest="sequence_ids",
        help=(
            "Select one train_* sequence for risk-stratified Validation; repeat for more. "
            "Output order and sample IDs remain canonical, independent of argument order."
        ),
    )
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="Stop at the first malformed source or encoding failure.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        summary = generate(
            args.raw_root,
            args.output_root,
            num_samples=args.num_samples,
            sequence_ids=args.sequence_ids,
            fail_fast=args.fail_fast,
        )
    except Exception as exc:  # noqa: BLE001 - CLI boundary reports task failures.
        print(f"Task 20 generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary.__dict__, sort_keys=True))
    return 0 if summary.failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
