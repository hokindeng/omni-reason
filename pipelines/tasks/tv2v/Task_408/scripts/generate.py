#!/usr/bin/env python3
"""Generate deterministic Task_408 four-file sample pairs."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import generate_dataset, write_report
from src.generator.render import verify_locked_runtime

FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if not result or result != sorted(set(result)):
        raise argparse.ArgumentTypeError(
            "candidate indices must be unique and in ascending order"
        )
    try:
        for item in result:
            config.candidate_seed(item)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=config.LOCAL_OUTPUT_ROOT,
        help=f"sample parent directory (default: {config.LOCAL_OUTPUT_ROOT})",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help=(
            "first N canonical candidates; default is the frozen "
            f"{config.EXPECTED_FULL_SAMPLES:,}-pair release"
        ),
    )
    parser.add_argument("--candidate-indices", type=parse_indices)
    parser.add_argument("--deep-media", action="store_true")
    parser.add_argument(
        "--formal",
        action="store_true",
        help="require the exact pinned linux/amd64 Python/Pillow/FFmpeg runtime",
    )
    parser.add_argument(
        "--producing-commit",
        help="exact clean host commit supplied by the formal container wrapper",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.candidate_indices is None:
        count = (
            config.EXPECTED_FULL_SAMPLES
            if args.num_samples is None
            else args.num_samples
        )
        if not 1 <= count <= config.EXPECTED_FULL_SAMPLES:
            parser.error(f"--num-samples must be in 1..{config.EXPECTED_FULL_SAMPLES}")
        indices = list(range(count))
    else:
        indices = args.candidate_indices
        if args.num_samples is not None and args.num_samples != len(indices):
            parser.error(
                "--num-samples must equal the explicit candidate count when both "
                "are supplied"
            )
    if args.formal:
        verify_locked_runtime()
        host_commit = os.environ.get("TASK408_CLEAN_CHECKOUT_COMMIT")
        if (
            host_commit is None
            or args.producing_commit != host_commit
            or FULL_COMMIT.fullmatch(host_commit) is None
        ):
            parser.error(
                "formal container generation requires the wrapper-verified clean "
                "host commit"
            )
    elif args.producing_commit is not None:
        parser.error("--producing-commit is accepted only with --formal")
    report = generate_dataset(
        args.output_root,
        repository_root=REPOSITORY_ROOT,
        candidate_indices=indices,
        commit=args.producing_commit,
        deep_media=args.deep_media,
    )
    if args.report:
        write_report(args.report, report)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
