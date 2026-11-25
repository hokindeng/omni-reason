#!/usr/bin/env python3
"""Independently audit a local Task 366 sample cohort."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.audit import audit_samples  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", required=True, type=Path)
    parser.add_argument("--ffprobe", default=shutil.which("ffprobe"))
    args = parser.parse_args()
    if not args.ffprobe:
        parser.error("ffprobe is required")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite {args.report}")
    report = audit_samples(
        args.output_root,
        expected_commit=args.expected_commit,
        ffprobe=args.ffprobe,
    )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
