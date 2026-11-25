#!/usr/bin/env python3
"""Build the deterministic SA-V candidate inventory for Task 658."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.source import PipelineError, build_candidate_inventory


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--summary", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=3_200)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    try:
        summary = build_candidate_inventory(
            raw_root=args.raw_root,
            output=args.output,
            summary_output=args.summary,
            requested_samples=args.num_samples,
            ffmpeg=args.ffmpeg,
            ffprobe=args.ffprobe,
            formal=args.formal,
            workers=args.workers,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
