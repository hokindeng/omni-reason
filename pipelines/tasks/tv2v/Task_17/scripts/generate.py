#!/usr/bin/env python3
"""Standard command-line entry point for the Task 17 SimB pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import resolve_clean_commit
from src.pipeline.config import DATASET_DIRECTORY, RAW_URI_PREFIX
from src.pipeline.pipeline import generate, parse_sample_ids, parse_splits
from src.pipeline.raw_s3 import RawS3Error, materialize_raw_s3, normalize_s3_prefix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert deterministic SimB train/test .hkl splits into Task 17 four-file V2V samples."
    )
    raw_source = parser.add_mutually_exclusive_group(required=True)
    raw_source.add_argument(
        "--raw-root",
        type=Path,
        help="Directory containing SimB train.hkl and test.hkl; no data is downloaded automatically.",
    )
    raw_source.add_argument(
        "--raw-s3-prefix",
        help=(
            "Explicitly download requested split files from the verified SimB Raw S3 prefix. "
            f"Only {RAW_URI_PREFIX} is accepted for this task."
        ),
    )
    parser.add_argument(
        "--raw-cache-dir",
        type=Path,
        help="Local cache for --raw-s3-prefix downloads; S3 mode requires this path.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help=f"Local parent directory for {DATASET_DIRECTORY}/; this command never uploads to S3.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        help="Generate only the first N deterministic candidates. Existing valid candidates count toward N and are skipped.",
    )
    parser.add_argument(
        "--sample-ids",
        help=(
            "Comma-separated canonical Task 17 IDs for a risk-stratified Validation selection. "
            "The pipeline still emits them in canonical train-then-test/source-index order."
        ),
    )
    parser.add_argument(
        "--splits",
        default="train,test",
        help="Comma-separated deterministic source order. Default: train,test.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Archive invalid existing samples under <output-root>/archive/YYYY-MM before regenerating them.",
    )
    parser.add_argument("--fail-fast", action="store_true", help="Stop at the first malformed source item or encode failure.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        splits = parse_splits(args.splits)
        selected_sample_ids = parse_sample_ids(args.sample_ids) if args.sample_ids else None
        if selected_sample_ids is not None and args.num_samples is not None:
            raise ValueError("--sample-ids cannot be combined with --num-samples")
        producing_commit = resolve_clean_commit(REPOSITORY_ROOT)
        raw_root = args.raw_root
        raw_uri_prefix = RAW_URI_PREFIX
        if args.raw_s3_prefix:
            if args.raw_cache_dir is None:
                raise ValueError("--raw-s3-prefix requires --raw-cache-dir")
            _, _, supplied_prefix = normalize_s3_prefix(args.raw_s3_prefix)
            if supplied_prefix != RAW_URI_PREFIX:
                raise ValueError(
                    f"Task 17 accepts only the verified Raw S3 prefix {RAW_URI_PREFIX}, got {supplied_prefix}"
                )
            materialized = materialize_raw_s3(supplied_prefix, args.raw_cache_dir, splits)
            raw_root = materialized.raw_root
            raw_uri_prefix = materialized.raw_uri_prefix
        elif args.raw_cache_dir is not None:
            raise ValueError("--raw-cache-dir is valid only with --raw-s3-prefix")
        summary = generate(
            raw_root,
            args.output_root,
            splits=splits,
            raw_uri_prefix=raw_uri_prefix,
            num_samples=args.num_samples,
            selected_sample_ids=selected_sample_ids,
            pipeline_commit=producing_commit,
            overwrite=args.overwrite,
            fail_fast=args.fail_fast,
        )
    except Exception as exc:
        print(f"Task 17 generation failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary.__dict__, sort_keys=True))
    return 0 if summary.failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
