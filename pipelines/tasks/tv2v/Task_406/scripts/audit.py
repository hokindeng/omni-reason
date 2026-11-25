#!/usr/bin/env python3
"""Audit Task_406 samples against the producing commit and analytical truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.generator.audit import audit_output_root  # noqa: E402


def _parse_sample_ids(value: str) -> set[str]:
    result = {part.strip() for part in value.split(",") if part.strip()}
    if not result:
        raise argparse.ArgumentTypeError("sample ID list cannot be empty")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int)
    parser.add_argument("--reencode-sample-ids", type=_parse_sample_ids)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = audit_output_root(
        args.output_root,
        expected_commit=args.expected_commit,
        expected_count=args.expected_count,
        reencode_sample_ids=args.reencode_sample_ids,
        require_canonical_encoder=True,
    )
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
