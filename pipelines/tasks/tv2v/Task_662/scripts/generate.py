#!/usr/bin/env python3
"""Generate deterministic Task_662 contact-response timing repair samples."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402
from src.generator.generator import generate_dataset  # noqa: E402


def parse_indices(value: str) -> list[int]:
    try:
        indices = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("candidate indices must be integers") from exc
    if not indices or indices != sorted(set(indices)):
        raise argparse.ArgumentTypeError(
            "candidate indices must be non-empty, unique, and ascending"
        )
    try:
        for index in indices:
            config.validate_candidate_index(index)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return indices


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--candidate-indices", type=parse_indices)
    selection.add_argument(
        "--num-samples",
        type=int,
        help="generate the first N candidates in deterministic order",
    )
    selection.add_argument(
        "--all",
        action="store_true",
        help=f"generate the complete {config.EXPECTED_FULL_SAMPLES}-sample pool",
    )
    parser.add_argument("--profile", choices=("formal", "preview"), default="formal")
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="preview-only development escape hatch; output is non-formal",
    )
    args = parser.parse_args()
    if args.allow_dirty and args.profile != "preview":
        parser.error("--allow-dirty requires --profile preview")
    if args.num_samples is not None and not (
        1 <= args.num_samples <= config.EXPECTED_FULL_SAMPLES
    ):
        parser.error(
            f"--num-samples must be in [1, {config.EXPECTED_FULL_SAMPLES}]"
        )
    if args.candidate_indices is not None:
        indices = args.candidate_indices
    else:
        count = args.num_samples or config.EXPECTED_FULL_SAMPLES
        indices = list(range(count))
    result = generate_dataset(
        args.output_root,
        repository_root=REPOSITORY_ROOT,
        candidate_indices=indices,
        profile_name=args.profile,
        ffmpeg=args.ffmpeg,
        ffprobe=args.ffprobe,
        allow_dirty=args.allow_dirty,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
