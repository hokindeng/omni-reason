#!/usr/bin/env python3
"""Audit existing Task 256 five-part RV2V sample directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import catalog, load_inventory  # noqa: E402
from src.pipeline.sample_io import validate_sample_dir  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--av2-root", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--verify-raw", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = load_inventory(args.inventory)
    candidates = {
        candidate.sample_id: candidate
        for candidate in catalog(
            inventory,
            annotation_root=args.annotation_root,
            av2_root=args.av2_root,
        )
    }
    rows = []
    for directory in sorted(path for path in args.sample_root.iterdir() if path.is_dir()):
        candidate = candidates.get(directory.name)
        if candidate is None:
            raise ValueError(f"unknown sample directory: {directory.name}")
        rows.append(
            validate_sample_dir(
                directory,
                candidate=candidate,
                expected_commit=args.expected_commit,
                verify_raw=args.verify_raw,
            )
        )
    if not rows:
        raise ValueError("sample audit is empty")
    report = {
        "schema": "task256-sample-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "all_valid": all(row["valid"] for row in rows),
        "samples": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "sample_count": len(rows)}))


if __name__ == "__main__":
    main()
