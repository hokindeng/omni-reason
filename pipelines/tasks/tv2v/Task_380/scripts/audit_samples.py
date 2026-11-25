#!/usr/bin/env python3
"""Independently audit generated Task 380 four-file sample directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import audit_sample  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    args = parser.parse_args()
    prefix = DEFAULT_CONFIG.sample_prefix + "_"
    roots = sorted(
        path
        for path in args.output_root.iterdir()
        if path.is_dir() and path.name.startswith(prefix)
    )
    if not roots:
        raise ValueError("no Task 380 sample directories found")
    results = [
        audit_sample(path, expected_commit=args.expected_commit) for path in roots
    ]
    fingerprints = [row["fingerprint"] for row in results]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("duplicate Task 380 sample fingerprints")
    print(
        json.dumps(
            {
                "schema_version": "task-380-output-audit/1",
                "sample_count": len(results),
                "unique_fingerprint_count": len(set(fingerprints)),
                "status": "PASS",
                "results": results,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
