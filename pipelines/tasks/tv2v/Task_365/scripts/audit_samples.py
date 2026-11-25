#!/usr/bin/env python3
"""Audit one or more generated Task 365 sample directories."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402
from src.pipeline.pipeline import audit_sample  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    prefix = DEFAULT_CONFIG.sample_prefix + "_"
    roots = sorted(
        path
        for path in args.output_root.iterdir()
        if path.is_dir() and not path.is_symlink() and path.name.startswith(prefix)
    )
    if not roots:
        raise ValueError("no Task 365 sample directories found")
    results = [
        audit_sample(path, expected_commit=args.expected_commit)
        for path in roots
    ]
    fingerprints = [result["fingerprint"] for result in results]
    if len(set(fingerprints)) != len(fingerprints):
        raise ValueError("duplicate logical sample fingerprint")
    report = {
        "schema_version": "task-365-output-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(results),
        "results": results,
        "valid": True,
    }
    if args.report is not None:
        if args.report.exists():
            raise FileExistsError(f"refusing to overwrite {args.report}")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
