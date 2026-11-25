#!/usr/bin/env python3
"""Standard Task_307 deterministic generation entry point."""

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


def _parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "candidate indices must be comma-separated integers"
        ) from exc
    if (
        not result
        or len(set(result)) != len(result)
        or any(item < 0 for item in result)
    ):
        raise argparse.ArgumentTypeError(
            "candidate indices must be unique and non-negative"
        )
    return result


def _validate_release_indices(indices: list[int]) -> None:
    """Reject an out-of-release candidate before any expensive rendering starts."""
    for candidate_index in indices:
        config.candidate_seed(candidate_index)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--candidate-indices", type=_parse_indices)
    args = parser.parse_args()
    if args.num_samples is not None and args.num_samples <= 0:
        parser.error("--num-samples must be positive")
    if args.candidate_indices is None:
        count = args.num_samples or config.EXPECTED_FULL_SAMPLES
        indices = list(range(count))
    else:
        indices = args.candidate_indices
        if args.num_samples is not None and args.num_samples != len(indices):
            parser.error(
                "when supplied with --candidate-indices, --num-samples must equal its length"
            )
    try:
        _validate_release_indices(indices)
    except ValueError as exc:
        parser.error(str(exc))
    result = generate_dataset(
        args.output_root,
        repository_root=REPOSITORY_ROOT,
        candidate_indices=indices,
    )
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
