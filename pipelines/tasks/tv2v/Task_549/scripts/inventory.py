#!/usr/bin/env python3
"""Census MOTSynth COCO annotations without extracting the video archives."""

from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any


WINDOW_FRAMES = 81
STRIDE = 81


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--window-frames", type=int, default=WINDOW_FRAMES)
    parser.add_argument("--stride", type=int, default=STRIDE)
    return parser.parse_args()


def sequence_report(payload: dict[str, Any], window_frames: int, stride: int) -> dict[str, Any]:
    images = payload.get("images", [])
    annotations = payload.get("annotations", [])
    frame_numbers = [int(item["frame_n"]) for item in images]
    frame_count = len(images)
    full_windows = max(0, (frame_count - window_frames) // stride + 1)
    category_ids = Counter(int(item.get("category_id", -1)) for item in annotations)
    keypoint_lengths = Counter(len(item.get("keypoints", [])) // 3 for item in annotations)
    records_with = {
        field: sum(1 for item in annotations if field in item)
        for field in (
            "bbox",
            "segmentation",
            "keypoints",
            "keypoints_3d",
            "ped_id",
            "model_id",
            "attributes",
            "is_blurred",
        )
    }
    return {
        "frames": frame_count,
        "frame_min": min(frame_numbers) if frame_numbers else None,
        "frame_max": max(frame_numbers) if frame_numbers else None,
        "annotations": len(annotations),
        "category_ids": dict(sorted(category_ids.items())),
        "keypoint_lengths": dict(sorted(keypoint_lengths.items())),
        "records_with": records_with,
        "full_windows": full_windows,
        "tail_frames_dropped": max(0, frame_count - full_windows * stride),
    }


def main() -> None:
    cli = parse_args()
    sequences: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(cli.annotations) as archive:
        members = sorted(
            member
            for member in archive.namelist()
            if member.startswith("annotations/") and member.endswith(".json")
        )
        for member in members:
            sequence = Path(member).stem.zfill(3)
            payload = json.loads(archive.read(member))
            sequences[sequence] = sequence_report(
                payload, cli.window_frames, cli.stride
            )

    totals = {
        "sequences": len(sequences),
        "frames": sum(item["frames"] for item in sequences.values()),
        "annotations": sum(item["annotations"] for item in sequences.values()),
        "full_windows": sum(item["full_windows"] for item in sequences.values()),
        "tail_frames_dropped": sum(
            item["tail_frames_dropped"] for item in sequences.values()
        ),
    }
    result = {
        "schema_version": "task549-inventory-1",
        "dataset": "MOTSynth",
        "window_frames": cli.window_frames,
        "stride": cli.stride,
        "totals": totals,
        "sequences": sequences,
    }
    cli.output.parent.mkdir(parents=True, exist_ok=True)
    cli.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sequences": len(sequences), "totals": totals}))


if __name__ == "__main__":
    main()
