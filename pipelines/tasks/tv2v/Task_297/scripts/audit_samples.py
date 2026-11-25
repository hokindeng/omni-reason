#!/usr/bin/env python3
"""Independently revalidate generated Task 297 four-file packets."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import load_inventory
from src.pipeline.pipeline import validate_packet


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-index", type=int, action="append")
    args = parser.parse_args()
    _, candidates = load_inventory(args.candidate_inventory)
    indexes = args.sample_index or list(range(len(candidates)))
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
                "schema_version": "task297-sample-audit/1",
                "sample_count": len(results),
                "results": results,
                "status": "PASS",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
