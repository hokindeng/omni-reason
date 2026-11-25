#!/usr/bin/env python3
"""Generate canonical Task_60 TCOW packages from an authorised local Raw mirror."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import RAW_URI_PREFIX
from src.pipeline.pipeline import generate


def _candidate_indices(value: str) -> list[int]:
    try:
        indices = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("--candidate-indices must be comma-separated positive integers") from exc
    if not indices or any(index <= 0 for index in indices) or len(set(indices)) != len(indices):
        raise argparse.ArgumentTypeError("--candidate-indices must be non-empty, unique positive integers")
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-root",
        default=os.environ.get("TCOW_RAW_ROOT"),
        help="Unpacked TCOW Rubric root (or set TCOW_RAW_ROOT).",
    )
    parser.add_argument("--output-root", required=True, help="Local directory for canonical packages.")
    parser.add_argument("--raw-uri-prefix", default=RAW_URI_PREFIX, help="Durable Raw S3 URI recorded in metadata.")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int, help="Generate only the first N deterministic eligible candidates.")
    selection.add_argument(
        "--candidate-indices", type=_candidate_indices,
        help="Generate comma-separated 1-based positions from the deterministic eligible-candidate list.",
    )
    parser.add_argument("--fail-fast", action="store_true", help="Raise on the first source or encoding failure.")
    args = parser.parse_args()
    if not args.raw_root:
        parser.error("--raw-root is required (or set TCOW_RAW_ROOT)")
    summary = generate(
        Path(args.raw_root),
        Path(args.output_root),
        raw_uri_prefix=args.raw_uri_prefix,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_indices,
        fail_fast=args.fail_fast,
    )
    print(
        f"candidates={summary.candidates} generated={summary.generated} "
        f"skipped={summary.skipped} failed={summary.failed}"
    )
    if summary.failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
