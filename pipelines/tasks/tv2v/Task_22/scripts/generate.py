#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import Task22Pipeline


def positive(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def non_negative(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be non-negative")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate deterministic Task 22 How2Sign subtitle-to-sign samples",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--output-root", type=Path, default=PIPELINE_ROOT / "output")
    parser.add_argument("--work-root", type=Path, default=PIPELINE_ROOT / ".cache")
    parser.add_argument(
        "--preflight", action="store_true",
        help="Validate frozen manifests/recovery/exclusion ledgers without rendering",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--num-samples", type=positive,
        help="Generate/resume the first N candidates in deterministic global order",
    )
    selection.add_argument(
        "--candidate-indices", type=non_negative, nargs="+",
        help="Generate/resume selected zero-based global candidate indices",
    )
    parser.add_argument(
        "--publish-prefix",
        help="Exact validation key prefix; Final prefixes and non-bound prefixes are rejected",
    )
    parser.add_argument(
        "--expected-head-sha",
        help="Full Git head required when --publish-prefix is used",
    )
    args = parser.parse_args()
    if args.publish_prefix and not args.expected_head_sha:
        parser.error("--publish-prefix requires --expected-head-sha")
    pipeline = Task22Pipeline(
        args.output_root,
        args.work_root,
        publish_prefix=args.publish_prefix,
        expected_head_sha=args.expected_head_sha,
    )
    if args.preflight:
        if args.num_samples is not None or args.candidate_indices is not None or args.publish_prefix:
            parser.error("--preflight cannot be combined with selection or publication")
        candidates, inventory = pipeline.inventory()
        result = {"status": "passed", "candidate_count": len(candidates), **inventory}
    else:
        if not args.expected_head_sha:
            parser.error("formal generation requires --expected-head-sha")
        result = pipeline.generate(
            num_samples=args.num_samples,
            candidate_indices=args.candidate_indices,
        )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
