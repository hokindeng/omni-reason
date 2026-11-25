#!/usr/bin/env python3
"""Deep-audit generated Task 658 samples against one candidate inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import PipelineError, validate_sample
from src.pipeline.source import load_candidates, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-inventory", required=True, type=Path)
    parser.add_argument("--candidate-summary", type=Path)
    parser.add_argument("--sample-root", required=True, type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--require-full", action="store_true")
    parser.add_argument("--sample-index", action="append", type=int, default=[])
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    try:
        rows = load_candidates(
            args.candidate_inventory,
            args.candidate_summary,
            require_full=args.require_full,
        )
        selected = rows
        if args.sample_index:
            if (
                len(set(args.sample_index)) != len(args.sample_index)
                or min(args.sample_index) < 0
                or max(args.sample_index) >= len(rows)
            ):
                raise PipelineError("--sample-index values must be unique and in range")
            selected = [rows[index] for index in args.sample_index]
        reports = [
            validate_sample(
                args.sample_root / row["sample_id"],
                row,
                expected_commit=args.expected_commit,
                ffmpeg=args.ffmpeg,
                ffprobe=args.ffprobe,
                deep=True,
            )
            for row in selected
        ]
        result = {
            "schema_version": "task-658-audit-report/1",
            "result": "PASS",
            "expected_commit": args.expected_commit,
            "full_candidate_count": len(rows),
            "selected_indices": [row["candidate_index"] for row in selected],
            "expected": len(selected),
            "passed": len(reports),
            "failed": 0,
            "samples": reports,
        }
        if args.report is not None:
            write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
