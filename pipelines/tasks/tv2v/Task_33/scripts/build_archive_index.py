#!/usr/bin/env python3
"""Create a video-to-Kinetics-tar index without extracting raw clips."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.vector import PipelineError, _write_jsonl, build_archive_index


def main() -> int:
    parser = argparse.ArgumentParser(description="Index MP4 members in a local staged Kinetics-700 archive tree.")
    parser.add_argument("--archives-root", required=True, type=Path)
    parser.add_argument("--output-index", required=True, type=Path)
    args = parser.parse_args()
    try:
        rows = build_archive_index(args.archives_root)
        _write_jsonl(args.output_index, rows)
    except PipelineError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"videos_indexed": len(rows), "index": str(args.output_index)}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
