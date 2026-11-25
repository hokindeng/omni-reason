#!/usr/bin/env python3
"""Build the deterministic Task 370 candidate inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import (  # noqa: E402
    PipelineError,
    build_candidate_inventory,
    write_json_create_only,
    write_jsonl_create_only,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the Task 370 candidate inventory.")
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Development only: permit a source subset instead of the frozen 137-video census.",
    )
    parser.add_argument(
        "--annotations-only",
        action="store_true",
        help="Build the annotation-defined census before local SEQ materialization.",
    )
    args = parser.parse_args()
    try:
        records, summary = build_candidate_inventory(
            args.raw_root,
            require_full_census=not args.allow_partial,
            require_seq_headers=not args.annotations_only,
        )
        write_jsonl_create_only(args.output, records)
        write_json_create_only(args.summary, summary)
    except (OSError, ValueError, PipelineError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
