#!/usr/bin/env python3
"""Build a selected immutable Task 365 S3 source inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.annotations import (  # noqa: E402
    build_candidate_inventory,
    candidates_from_inventory,
)
from src.pipeline.source import build_source_inventory  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--video-id", action="append", required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    candidates = candidates_from_inventory(
        build_candidate_inventory(args.raw_root / "labels" / "labels")
    )
    eligible = {candidate.video_id for candidate in candidates}
    missing = sorted(set(args.video_id) - eligible, key=int)
    if missing:
        raise ValueError(f"video IDs are not eligible: {missing}")
    inventory = build_source_inventory(
        raw_root=args.raw_root,
        video_ids=args.video_id,
        client=boto3.client("s3"),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "ok",
                "video_count": len(inventory["videos"]),
                "annotation_count": len(inventory["annotations"]),
                "source_inventory_sha256": inventory["source_inventory_sha256"],
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
