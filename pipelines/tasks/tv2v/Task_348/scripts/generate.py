#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = ROOT.parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import Task348Pipeline, verify_archive  # noqa: E402
from src.pipeline.s3_store import publish_validation_samples  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 348 PandaSet samples"
    )
    parser.add_argument(
        "--raw-root",
        required=True,
        type=Path,
        help="Directory containing pandaset/<sequence>/...",
    )
    parser.add_argument(
        "--output-root",
        help="Local directory or exact run-scoped s3:// Validation prefix",
    )
    parser.add_argument(
        "--num-samples", type=int, help="Generate the first N canonical candidates"
    )
    parser.add_argument(
        "--sample-indices", help="Comma-separated one-based canonical candidate indices"
    )
    parser.add_argument(
        "--inventory-only",
        action="store_true",
        help="Validate source and print the frozen census",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Optionally verify the retained pandaset.zip before generation",
    )
    parser.add_argument(
        "--allow-dirty-for-testing",
        action="store_true",
        help="Use only for local synthetic tests",
    )
    parser.add_argument(
        "--s3-receipt-output",
        type=Path,
        help="Required new local receipt path when --output-root uses s3://",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_samples is not None and args.num_samples < 1:
        raise SystemExit("--num-samples must be positive")
    try:
        indices = (
            {int(value) for value in args.sample_indices.split(",")}
            if args.sample_indices
            else None
        )
    except ValueError as exc:
        raise SystemExit(
            "--sample-indices must contain positive comma-separated integers"
        ) from exc
    if indices and min(indices) < 1:
        raise SystemExit(
            "--sample-indices must contain positive comma-separated integers"
        )
    if indices and args.num_samples is not None and len(indices) != args.num_samples:
        raise SystemExit(
            "--num-samples must equal the number of unique --sample-indices"
        )
    if not args.inventory_only and args.output_root is None:
        raise SystemExit("--output-root is required unless --inventory-only is used")
    if args.archive:
        verify_archive(args.archive)
    pipeline = Task348Pipeline(
        REPOSITORY_ROOT, allow_dirty_for_testing=args.allow_dirty_for_testing
    )
    if args.inventory_only:
        candidates = pipeline.inventory(args.raw_root)
        split_counts: dict[str, int] = {}
        for candidate in candidates:
            split_counts[candidate.split] = split_counts.get(candidate.split, 0) + 1
        print(f"sequences=103 candidates={len(candidates)} split_counts={split_counts}")
        return
    assert args.output_root is not None
    if args.output_root.startswith("s3://"):
        if args.s3_receipt_output is None:
            raise SystemExit("--s3-receipt-output is required for an S3 destination")
        candidates = pipeline.inventory(args.raw_root)
        if indices is not None:
            selected = [
                candidate for candidate in candidates if candidate.index in indices
            ]
            if len(selected) != len(indices):
                raise SystemExit("--sample-indices contains an unknown candidate")
        else:
            selected = (
                list(candidates[: args.num_samples])
                if args.num_samples
                else list(candidates)
            )
        receipt = publish_validation_samples(
            pipeline,
            selected,
            args.output_root,
            receipt_output=args.s3_receipt_output,
        )
        print(json.dumps(receipt, sort_keys=True))
    else:
        for result in pipeline.generate(
            args.raw_root,
            Path(args.output_root),
            num_samples=args.num_samples,
            sample_indices=indices,
        ):
            print(f"{result.status} {result.sample_id} {result.path}")


if __name__ == "__main__":
    main()
