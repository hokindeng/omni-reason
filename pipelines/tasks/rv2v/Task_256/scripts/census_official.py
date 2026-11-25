#!/usr/bin/env python3
"""Complete read-only OpenLane/AV2 population census without payload download."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore import UNSIGNED
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import build_inventory, scan_scene  # noqa: E402
from src.pipeline.config import DEFAULT_CONFIG  # noqa: E402


def _camera_row(client: object, row: dict[str, Any]) -> dict[str, Any]:
    config = DEFAULT_CONFIG
    prefix = (
        f"datasets/av2/sensor/{row['split']}/{row['av2_log_id']}/"
        f"sensors/cameras/{config.camera_name}/"
    )
    response = client.list_objects_v2(Bucket="argoverse", Prefix=prefix)  # type: ignore[attr-defined]
    objects = list(response.get("Contents", []))
    while response.get("IsTruncated"):
        response = client.list_objects_v2(  # type: ignore[attr-defined]
            Bucket="argoverse",
            Prefix=prefix,
            ContinuationToken=response["NextContinuationToken"],
        )
        objects.extend(response.get("Contents", []))
    bounded = sorted(
        (
            item
            for item in objects
            if str(item["Key"]).endswith(".jpg")
            and int(row["first_annotation_timestamp_ns"])
            <= int(Path(str(item["Key"])).stem)
            <= int(row["last_annotation_timestamp_ns"])
        ),
        key=lambda item: int(Path(str(item["Key"])).stem),
    )
    selected = bounded[config.frame_decimation_phase :: config.frame_decimation_step]
    if len(selected) < config.minimum_clip_frames:
        raise ValueError(
            f"official AV2 log too short after decimation: {row['split']}/{row['segment_id']}"
        )
    timestamps = [int(Path(str(item["Key"])).stem) for item in selected]
    result = dict(row)
    result.update(
        {
            "bounded_source_frame_count": len(bounded),
            "output_frame_count": len(selected),
            "first_output_timestamp_ns": timestamps[0],
            "last_output_timestamp_ns": timestamps[-1],
            "camera_source_manifest": [
                {
                    "timestamp_ns": int(Path(str(item["Key"])).stem),
                    "upstream_key": str(item["Key"]),
                    "bytes": int(item["Size"]),
                    "etag": str(item.get("ETag", "")).strip('"'),
                }
                for item in selected
            ],
        }
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotation-root", type=Path, required=True)
    parser.add_argument("--stage-report", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    annotation_rows = [
        scan_scene(
            args.annotation_root,
            None,
            split=split,
            segment_id=directory.name,
        )
        for split in ("train", "val")
        for directory in sorted((args.annotation_root / split).iterdir())
        if directory.is_dir()
    ]
    client = boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=40,
            connect_timeout=20,
            read_timeout=60,
            retries={"max_attempts": 6, "mode": "adaptive"},
        ),
    )
    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=32) as pool:
        futures = [pool.submit(_camera_row, client, row) for row in annotation_rows]
        for completed, future in enumerate(as_completed(futures), start=1):
            rows.append(future.result())
            if completed % 100 == 0 or completed == len(futures):
                print(f"official census {completed}/{len(futures)}", flush=True)
    if args.stage_report:
        report = json.loads(args.stage_report.read_text(encoding="utf-8"))
        staged = {
            (str(row["split"]), str(row["segment_id"])): row
            for row in report["scenes"]
        }
        for row in rows:
            item = staged.get((str(row["split"]), str(row["segment_id"])))
            if item:
                row["raw_identity"] = {
                    "annotation_archive": item["annotation_archive"],
                    "pose": item["pose"],
                    "calibration": item["scene_manifest"],
                    "camera_manifest": item["camera_manifest"],
                }
    inventory = build_inventory(rows, complete_population=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "scene_count": inventory["scene_count"],
                "candidate_count": inventory["candidate_count"],
                "output_frame_count": inventory["output_frame_count"],
                "inventory_digest": inventory["inventory_digest"],
            }
        )
    )


if __name__ == "__main__":
    main()
