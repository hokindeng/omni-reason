#!/usr/bin/env python3
"""Prove two Task 658 sample roots byte-identical without modifying either."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import CANONICAL_FILES, PipelineError
from src.pipeline.source import write_json


def _digest(path: Path) -> tuple[int, str]:
    payload = path.read_bytes()
    return len(payload), hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--left", required=True, type=Path)
    parser.add_argument("--right", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        prefix = "Task_658_temporal_focus_breathing_correction_"
        left_ids = sorted(
            path.name
            for path in args.left.iterdir()
            if path.is_dir() and path.name.startswith(prefix)
        )
        right_ids = sorted(
            path.name
            for path in args.right.iterdir()
            if path.is_dir() and path.name.startswith(prefix)
        )
        if not left_ids or left_ids != right_ids:
            raise PipelineError("sample directory sets differ or are empty")
        rows = []
        for sample_id in left_ids:
            for filename in CANONICAL_FILES:
                left = _digest(args.left / sample_id / filename)
                right = _digest(args.right / sample_id / filename)
                if left != right:
                    raise PipelineError(f"payload differs: {sample_id}/{filename}")
                rows.append(
                    {
                        "sample_id": sample_id,
                        "file": filename,
                        "bytes": left[0],
                        "sha256": left[1],
                    }
                )
        report = {
            "schema_version": "task-658-byte-reproduction/1",
            "result": "PASS",
            "sample_count": len(left_ids),
            "object_count": len(rows),
            "objects": rows,
        }
        if args.output is not None:
            write_json(args.output, report)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
