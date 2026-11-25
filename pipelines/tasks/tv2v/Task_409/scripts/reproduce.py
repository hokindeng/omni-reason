#!/usr/bin/env python3
"""Compare at least three Task_409 samples byte-for-byte across two machines."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config
from src.generator.generator import validate_sample, write_report


def parse_indices(value: str) -> list[int]:
    try:
        result = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "indices must be comma-separated integers"
        ) from exc
    if len(result) < 3 or result != sorted(set(result)):
        raise argparse.ArgumentTypeError(
            "D3 reproduction requires at least three unique ascending indices"
        )
    try:
        for item in result:
            config.candidate_seed(item)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left-root", type=Path, required=True)
    parser.add_argument("--right-root", type=Path, required=True)
    parser.add_argument("--left-label", required=True)
    parser.add_argument("--right-label", required=True)
    parser.add_argument("--candidate-indices", type=parse_indices, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for candidate_index in args.candidate_indices:
        left = validate_sample(
            args.left_root / config.sample_id(candidate_index),
            candidate_index=candidate_index,
            commit=args.expected_commit,
            deep_media=True,
        )
        right = validate_sample(
            args.right_root / config.sample_id(candidate_index),
            candidate_index=candidate_index,
            commit=args.expected_commit,
            deep_media=True,
        )
        if left["file_sha256"] != right["file_sha256"]:
            raise ValueError(
                f"candidate {candidate_index} differs across reproduction roots"
            )
        rows.append(
            {
                "candidate_index": candidate_index,
                "sample_id": config.sample_id(candidate_index),
                "file_sha256": left["file_sha256"],
            }
        )
    report = {
        "schema": "task409-d3-reproduction/1",
        "status": "PASS",
        "equivalence": "byte-identical",
        "left_label": args.left_label,
        "right_label": args.right_label,
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "object_count": len(rows) * len(config.CANONICAL_FILES),
        "samples": rows,
    }
    write_report(args.output, report)
    print(json.dumps(report, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
