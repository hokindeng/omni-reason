#!/usr/bin/env python3
"""Standard Task 278 generation entry point."""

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
        description="Generate deterministic Task 278 stutter/smooth gameplay pairs"
    )
    default_root = Path(tempfile.gettempdir()) / "tv2v-task278-output"
    default_cache = Path(tempfile.gettempdir()) / "tv2v-task278-cache"
    parser.add_argument("--output-root", type=Path, default=default_root)
    parser.add_argument("--cache-root", type=Path, default=default_cache)
    parser.add_argument(
        "--raw-local-root",
        type=Path,
        help="Optional exact-checksum local Raw cache arranged as <episode>/<payload>",
    )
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
        help="Process a frozen task278-gate-b-selection/2 representative set",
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
        help="Run the full deterministic census without rendering samples",
    )
    parser.add_argument(
        "--inventory-workers",
        type=positive_int,
        default=1,
        help="Bounded full-census workers (1-64; used only with --inventory-only)",
    )
    parser.add_argument(
        "--generation-workers",
        type=positive_int,
        default=1,
        help="Bounded rendering/publication workers (1-64)",
    )
    parser.add_argument(
        "--validation-s3-uri",
        help="Exact generation-run-bound Gate B Validation prefix",
    )
    parser.add_argument(
        "--validation-run-id",
        help="64-character generation run ID required with Validation URI",
    )
    parser.add_argument(
        "--final-s3-uri",
        help="Exact canonical Final prefix; only after Gate B merge and authorization",
    )
    parser.add_argument(
        "--full-plan",
        type=Path,
        help="Exact immutable task278-full-plan/2 JSON for selected canonical Final",
    )
    parser.add_argument(
        "--full-shard-index",
        type=nonnegative_int,
        help="Zero-based immutable Full shard index",
    )
    args = parser.parse_args()
    modes = sum(
        bool(value)
        for value in (args.local_only, args.validation_s3_uri, args.final_s3_uri)
    )
    if modes != 1:
        parser.error(
            "use exactly one of --local-only, --validation-s3-uri, or --final-s3-uri"
        )
    selectors = sum(
        value is not None
        for value in (args.num_samples, args.candidate_index, args.selection_file)
    )
    if selectors > 1:
        parser.error("use only one sample selector")
    if args.inventory_only and selectors:
        parser.error("--inventory-only does not accept sample selectors")
    if args.inventory_workers > 64:
        parser.error("--inventory-workers must be between 1 and 64")
    if args.generation_workers > 64:
        parser.error("--generation-workers must be between 1 and 64")
    if not args.inventory_only and args.inventory_workers != 1:
        parser.error("--inventory-workers is used only with --inventory-only")
    if bool(args.validation_s3_uri) != bool(args.validation_run_id):
        parser.error(
            "--validation-s3-uri and --validation-run-id must be supplied together"
        )
    if bool(args.full_plan) != (args.full_shard_index is not None):
        parser.error("--full-plan and --full-shard-index must be supplied together")
    if args.full_plan and not args.final_s3_uri:
        parser.error("--full-plan is valid only with --final-s3-uri")
    if args.full_plan and selectors:
        parser.error("--full-plan does not accept sample selectors")

    from src.pipeline.pipeline import TaskPipeline, result_json

    pipeline = TaskPipeline(
        output_root=args.output_root,
        cache_root=args.cache_root,
        raw_local_root=args.raw_local_root,
        local_only=args.local_only,
        validation_s3_uri=args.validation_s3_uri,
        validation_run_id=args.validation_run_id,
        final_s3_uri=args.final_s3_uri,
        num_samples=args.num_samples,
        candidate_indices=args.candidate_index,
        selection_file=args.selection_file,
        aws_profile=args.aws_profile,
        inventory_only=args.inventory_only,
        inventory_workers=args.inventory_workers,
        generation_workers=args.generation_workers,
        full_plan=args.full_plan,
        full_shard_index=args.full_shard_index,
    )
    print(result_json(pipeline.run()), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
