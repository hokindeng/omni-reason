#!/usr/bin/env python3
"""Independently audit generated Task 398 sample directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.pipeline import audit_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-id", action="append", default=[])
    args = parser.parse_args()
    available = {
        path.name: path
        for path in args.output_root.iterdir()
        if path.is_dir() and path.name.startswith("Task_398_")
    }
    if args.sample_id:
        if len(args.sample_id) != len(set(args.sample_id)):
            raise ValueError("sample IDs must be unique")
        if any(
            Path(sample_id).name != sample_id or not sample_id.startswith("Task_398_")
            for sample_id in args.sample_id
        ):
            raise ValueError("invalid Task 398 sample ID")
        missing = sorted(set(args.sample_id) - set(available))
        if missing:
            raise ValueError(f"requested samples are missing: {missing}")
        roots = [available[sample_id] for sample_id in sorted(args.sample_id)]
    else:
        roots = [available[name] for name in sorted(available)]
    if not roots:
        raise ValueError("no Task 398 samples found")
    results = [
        audit_sample(path, expected_commit=args.expected_commit) for path in roots
    ]
    print(json.dumps({"status": "PASS", "results": results}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
