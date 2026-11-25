#!/usr/bin/env python3
"""Generate deterministic Task_450 four-file samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src import config
from src.generator import generate_dataset


def parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError(
            "candidate indices must be non-empty and unique"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        required=True,
        help="verified Objaverse root containing metadata/ and object-paths.json.gz",
    )
    parser.add_argument("--asset-inventory", required=True)
    parser.add_argument("--asset-root", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", type=parse_indices)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--failure-root")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="development preview only; forbidden for formal Validation/Full",
    )
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.start_index < 0:
        parser.error("--start-index must be non-negative")
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be supplied together")
    if args.continue_on_error != (args.failure_root is not None):
        parser.error("--continue-on-error and --failure-root must be supplied together")
    if args.num_shards is not None:
        if args.candidate_indices is not None or args.num_samples is not None:
            parser.error("sharding cannot be combined with explicit candidates/count")
        if args.start_index != 0:
            parser.error("sharding cannot be combined with --start-index")
        if args.num_shards <= 0 or not 0 <= args.shard_index < args.num_shards:
            parser.error("invalid shard index/count")
        indices = list(
            range(args.shard_index, config.EXPECTED_FULL_SAMPLES, args.num_shards)
        )
    elif args.candidate_indices is None:
        stop = (
            args.start_index + args.num_samples
            if args.num_samples is not None
            else config.EXPECTED_FULL_SAMPLES
        )
        indices = list(range(args.start_index, stop))
    else:
        indices = args.candidate_indices
        if args.start_index != 0:
            parser.error("--start-index cannot be combined with explicit candidates")
        if args.num_samples is not None and args.num_samples != len(indices):
            parser.error(
                "--num-samples must equal the explicit candidate count"
            )
    try:
        for index in indices:
            config.validate_candidate_index(index)
    except ValueError as exc:
        parser.error(str(exc))
    result = generate_dataset(
        source_root=args.source_root,
        asset_inventory=args.asset_inventory,
        asset_root=args.asset_root,
        output_root=args.output_root,
        repository_root=REPOSITORY_ROOT,
        candidate_indices=indices,
        continue_on_error=args.continue_on_error,
        failure_root=args.failure_root,
        allow_dirty=args.allow_dirty,
    )
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
