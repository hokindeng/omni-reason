from __future__ import annotations

import argparse
import csv
import io
import json
from pathlib import Path

import boto3


BUCKET = "__OMNI_TV2V_BUCKET__"
ROOT = "raw/taxonomy/Task_18_cooking_next/EPIC-KITCHENS-100"
INFO_KEY = f"{ROOT}/annotations/EPIC_100_video_info.csv"
CROPS = (
    {"name": "balanced_70", "width_ratio": 0.70, "height_ratio": 0.70, "x_anchor": 0.5, "y_anchor": 0.5},
    {"name": "horizontal_67", "width_ratio": 0.67, "height_ratio": 1.0, "x_anchor": 0.5, "y_anchor": 0.5},
    {"name": "vertical_67", "width_ratio": 1.0, "height_ratio": 0.67, "x_anchor": 0.5, "y_anchor": 0.5},
    {"name": "left_context_72", "width_ratio": 0.72, "height_ratio": 1.0, "x_anchor": 0.0, "y_anchor": 0.5},
    {"name": "right_context_72", "width_ratio": 0.72, "height_ratio": 1.0, "x_anchor": 1.0, "y_anchor": 0.5},
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build deterministic EPIC Task 23 candidates")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-seconds", type=float, default=2.0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.window_seconds <= 0 or (args.limit is not None and args.limit <= 0):
        parser.error("window seconds and limit must be positive")
    return args


def main() -> None:
    args = parse_args()
    s3 = boto3.client("s3")
    info = s3.get_object(Bucket=BUCKET, Key=INFO_KEY)["Body"].read().decode("utf-8")
    durations = {row["video_id"]: float(row["duration"]) for row in csv.DictReader(io.StringIO(info))}
    keys = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=BUCKET, Prefix=f"{ROOT}/"):
        keys.extend(item["Key"] for item in page.get("Contents", [])
                    if item["Key"].lower().endswith((".mp4", ".avi", ".mov", ".mkv", ".webm")))
    candidates = []
    for key in sorted(keys):
        video_id = Path(key).stem
        if video_id not in durations:
            raise ValueError(f"duration missing for {video_id}")
        for window_index in range(int(durations[video_id] // args.window_seconds)):
            index = len(candidates)
            candidates.append({
                "dataset": "EPIC-KITCHENS-100", "split": "train",
                "source_id": f"{video_id}/window-{window_index:06d}",
                "media_uri": f"s3://{BUCKET}/{key}", "source_uri": f"s3://{BUCKET}/{key}",
                "window": {"start_seconds": window_index * args.window_seconds,
                           "duration_seconds": args.window_seconds},
                "crop": CROPS[index % len(CROPS)],
            })
            if args.limit is not None and len(candidates) >= args.limit:
                break
        if args.limit is not None and len(candidates) >= args.limit:
            break
    payload = {"schema": "task23-candidates/1", "source_inventory": f"s3://{BUCKET}/{INFO_KEY}",
               "window_seconds": args.window_seconds, "candidates": candidates}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"direct_videos": len(keys), "duration_matched": len(durations),
                      "candidate_count": len(candidates)}, indent=2))


if __name__ == "__main__":
    main()
