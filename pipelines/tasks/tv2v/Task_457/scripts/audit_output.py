#!/usr/bin/env python3
"""Revalidate a Task 457 output selection without writing sample bytes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.candidates import load_candidate_inventory, select_candidates
from src.pipeline.pipeline import validate_sample_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-index", type=int, action="append", default=[])
    args = parser.parse_args()
    _, candidates = load_candidate_inventory(args.candidate_inventory.resolve())
    selected = select_candidates(
        candidates,
        num_samples=args.num_samples,
        selected_indices=args.sample_index,
    )
    results = [
        validate_sample_dir(
            args.output_root.resolve() / candidate.sample_id,
            candidate=candidate,
            source_path=args.raw_root.resolve() / candidate.video_relative_path,
            expected_commit=args.expected_commit,
            task_root=TASK_ROOT,
        )
        for candidate in selected
    ]
    fingerprints = [item["sample_fingerprint"] for item in results]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("audited output contains duplicate logical fingerprints")
    print(json.dumps({
        "schema_version": "task457-output-audit/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "results": results,
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, KeyError, OSError, TypeError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
