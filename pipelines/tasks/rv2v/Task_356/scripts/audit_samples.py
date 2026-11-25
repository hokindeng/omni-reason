#!/usr/bin/env python3
"""Independently revalidate existing Task_356 five-part RV2V packets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import load_candidates  # noqa: E402
from src.pipeline.pipeline import validate_packet  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-index", type=int, action="append")
    args = parser.parse_args()
    inventory, candidates = load_candidates(args.raw_root)
    indexes = (
        args.sample_index
        if args.sample_index is not None
        else list(range(len(candidates)))
    )
    if len(indexes) != len(set(indexes)):
        raise ValueError("sample indexes must be unique")
    if indexes and (min(indexes) < 0 or max(indexes) >= len(candidates)):
        raise ValueError("sample index is outside the candidate inventory")
    results = [
        validate_packet(
            args.output_root / candidates[index].sample_id,
            candidate=candidates[index],
            expected_commit=args.expected_commit,
        )
        for index in indexes
    ]
    print(
        json.dumps(
            {
                "schema_version": "task356-sample-audit/1",
                "candidate_inventory": inventory,
                "sample_count": len(results),
                "results": results,
                "status": "PASS",
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
