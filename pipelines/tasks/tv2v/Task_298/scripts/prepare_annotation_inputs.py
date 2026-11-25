#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import boto3


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import REGION  # noqa: E402
from src.pipeline.source import load_manifest, resolve_candidate  # noqa: E402


def _ordinals(value: str) -> list[int]:
    result = [int(item) for item in value.split(",") if item.strip()]
    if not result or len(result) != len(set(result)) or any(item < 0 for item in result):
        raise argparse.ArgumentTypeError("ordinals must be unique non-negative integers")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordinals", required=True, type=_ordinals)
    parser.add_argument("--output-json", required=True, type=Path)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name=REGION)
    manifest = load_manifest(s3)
    items = []
    for ordinal in args.ordinals:
        candidate = resolve_candidate(s3, manifest, ordinal)
        video = candidate.raw_objects["video"]
        items.append({
            "ordinal": ordinal,
            "source_uuid": candidate.source_uuid,
            "camera_role": candidate.camera_role,
            "video_version_id": video["version_id"],
            "video_s3_uri": video["uri"],
            "source_task": candidate.source_task,
        })
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(items, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"count": len(items), "output": str(args.output_json)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
