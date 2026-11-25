#!/usr/bin/env python3
"""Standard Task 296 generation entry point."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return parsed


def nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 296 sparse/full dance-motion pairs"
    )
    default_root = Path(tempfile.gettempdir()) / "tv2v-task296-output"
    default_cache = Path(tempfile.gettempdir()) / "tv2v-task296-cache"
    parser.add_argument("--output-root", type=Path, default=default_root)
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument(
        "--num-samples",
        type=positive_int,
        help="Process the first N canonical candidates, including valid resumed samples",
    )
    parser.add_argument(
        "--candidate-index",
        action="append",
        type=nonnegative_int,
        help="Process an explicit canonical candidate index; repeat for several",
    )
    parser.add_argument(
        "--selection-file",
        type=Path,
        help="Process a frozen task296-gate-b-selection/3 representative set",
    )
    parser.add_argument("--pairing-audit", type=Path, help="Pinned local pairing-audit override")
    parser.add_argument(
        "--video-root",
        type=Path,
        help="Local directory containing exact checksum-matching source video names",
    )
    parser.add_argument("--aws-profile", help="Optional existing boto3 profile name")
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Generate local implementation evidence without S3 publication",
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Run the full deterministic census without rendering media",
    )
    parser.add_argument(
        "--validation-s3-uri",
        help="Exact generation-run-bound Gate B Validation prefix",
    )
    parser.add_argument(
        "--validation-run-id",
        help="64-character run ID required with Validation URI",
    )
    parser.add_argument(
        "--final-s3-uri",
        help="Exact canonical Final prefix; only after Gate B merge",
    )
    args = parser.parse_args()
    modes = sum(
        bool(value)
        for value in (args.local_only, args.validation_s3_uri, args.final_s3_uri)
    )
    if modes != 1:
        parser.error("use exactly one of --local-only, --validation-s3-uri, or --final-s3-uri")
    selectors = sum(
        value is not None
        for value in (args.num_samples, args.candidate_index, args.selection_file)
    )
    if selectors > 1:
        parser.error("use only one of --num-samples, --candidate-index, or --selection-file")
    if args.inventory_only and selectors:
        parser.error("--inventory-only does not accept sample selectors")
    if bool(args.validation_s3_uri) != bool(args.validation_run_id):
        parser.error("--validation-s3-uri and --validation-run-id must be supplied together")

    from src.pipeline.pipeline import TaskPipeline, result_json

    pipeline = TaskPipeline(
        output_root=args.output_root,
        local_only=args.local_only,
        validation_s3_uri=args.validation_s3_uri,
        validation_run_id=args.validation_run_id,
        final_s3_uri=args.final_s3_uri,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_index,
        selection_file=args.selection_file,
        cache_root=args.cache_root,
        pairing_audit=args.pairing_audit,
        video_root=args.video_root,
        aws_profile=args.aws_profile,
        inventory_only=args.inventory_only,
    )
    print(result_json(pipeline.run()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
