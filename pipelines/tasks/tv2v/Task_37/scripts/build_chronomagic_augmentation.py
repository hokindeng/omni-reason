#!/usr/bin/env python3
"""Build the exact version-bound Task 37 ChronoMagic augmentation inventory."""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
from pathlib import Path

from src.pipeline.pipeline import _continuous_video_continuity


RELEASE_ID = "commons-chronomagic-cc-by-4-v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _timestamp(ordinal: int, fps: float) -> str:
    return (datetime(2000, 1, 1, tzinfo=timezone.utc) + timedelta(seconds=ordinal / fps)).isoformat()


def _record(path: Path, relative: str) -> dict:
    return {"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full-audit", type=Path, required=True)
    parser.add_argument("--window-audit", type=Path, required=True)
    parser.add_argument("--exact-audit", type=Path, required=True)
    parser.add_argument("--frame-audit", type=Path, required=True)
    parser.add_argument("--versions", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    full = json.loads(args.full_audit.read_text())
    full_by_id = {row["video_id"]: row for row in full["rows"]}
    exact = json.loads(args.exact_audit.read_text())
    selected = [row for row in exact["rows"] if row["exact_pass"]]
    frame_audit = json.loads(args.frame_audit.read_text())
    frames = {row["relative_key"]: row for row in frame_audit["rows"]}
    versions = json.loads(args.versions.read_text())
    sources = []
    for offset, row in enumerate(selected):
        upstream = full_by_id[row["video_id"]]
        stream = next(value for value in upstream["media_probe"]["streams"] if value.get("codec_type") == "video")
        numerator, denominator = stream["avg_frame_rate"].split("/", 1)
        fps = float(numerator) / float(denominator)
        sequence_id = f"chronomagic:{row['video_id']}"
        region = f"{sequence_id}:full-frame"
        frame_records = []
        for ordinal in range(row["start_frame"], row["start_frame"] + 48):
            relative = f"chronomagic-cc-by-4-v1/frames/{row['video_id']}/frame_{ordinal:09d}.png"
            identity = frames[relative]
            frame_records.append({
                "archive_member": f"decoded-frame-{ordinal:09d}",
                "bytes": identity["bytes"], "camera_region": region,
                "capture_order": ordinal, "capture_timestamp": _timestamp(ordinal, fps),
                "height": identity["height"], "quality": identity["quality"],
                "quality_method": "pillow-box-gray-v1", "relative_key": relative,
                "release_id": RELEASE_ID, "sequence_id": sequence_id,
                "sha256": identity["sha256"], "source_decoded_rgb_sha256": identity["source_decoded_rgb_sha256"],
                "source_frame_index": ordinal, "version_id": versions[relative], "width": identity["width"],
            })
        green = row["exact_green"]
        video_relative = f"chronomagic-cc-by-4-v1/videos/{row['filename']}"
        video_path = args.raw_root / video_relative
        source = {
            "boundary_gap_seconds": (
                datetime.fromisoformat(frame_records[24]["capture_timestamp"])
                - datetime.fromisoformat(frame_records[23]["capture_timestamp"])
            ).total_seconds(),
            "camera_region": f"{sequence_id}:fixed-crop-0-0-512-288",
            "construction_method": "chronomagic-consecutive-decoded-frames-v1",
            "crop": "crop plant", "crop_box": [0, 0, 512, 288],
            "dataset": "ChronoMagic crop-growth subset", "index": 1000 + offset,
            "input_frames": frame_records[:24], "input_phase": "visible germination or early seedling growth",
            "input_visibility_lane": "visible_plant",
            "license": {"name": "CC BY 4.0", "source": "ChronoMagic dataset card"},
            "prediction_horizon_seconds": (
                datetime.fromisoformat(frame_records[-1]["capture_timestamp"])
                - datetime.fromisoformat(frame_records[23]["capture_timestamp"])
            ).total_seconds(), "prompt_days": 0,
            "raw_camera_region": region,
            "regime": {
                "type": "sowing_seedling_development",
                "prompt_summary": "the recorded continuous time-lapse growing conditions",
                "record": {"locator": f"ChronoMagic_train.csv:{row['video_id']}", "caption": row["caption"]},
            },
            "release_id": RELEASE_ID, "reserved_middle_frame_count": 0,
            "semantic_profile": "continuous-visible-growth-v1",
            "semantic_quality": {
                "input_first_green_fraction": green[0], "input_last_green_fraction": green[1],
                "target_first_green_fraction": green[2], "target_last_green_fraction": green[3],
                "boundary_green_delta": green[2] - green[1],
                "boundary_green_ratio": green[2] / max(green[1], 1e-6),
                "full_green_delta": green[3] - green[0],
                "full_green_ratio": green[3] / max(green[0], 1e-6),
            },
            "sequence_id": sequence_id,
            "source_block_count": upstream["decoded_frame_count"] // 48,
            "source_block_index": row["start_frame"] // 48,
            "source_id": f"chronomagic:{row['video_id']}:{row['start_frame']:09d}",
            "source_priority": 90,
            "source_video": {
                "relative_key": video_relative, "bytes": video_path.stat().st_size,
                "sha256": _sha256(video_path), "version_id": versions[video_relative],
                "decoded_frame_count": upstream["decoded_frame_count"],
                "capture_clock": {"basis": "decoded original frame ordinal", "fps": fps},
                "upstream_video_id": row["video_id"],
            },
            "split": ("test" if offset % 10 == 0 else "val" if offset % 10 == 1 else "train"),
            "stage_review_method": "full-corpus-caption-plus-exact-window-audit",
            "target_frames": frame_records[24:], "target_stage": "visibly_grown",
            "quality": row["exact_quality"],
        }
        source["continuity_quality"] = _continuous_video_continuity(source)
        sources.append(source)
    payload = {
        "schema_version": "task37-chronomagic-augmentation/1.0.0", "status": "PASS",
        "sample_count": len(sources), "frame_count": len(sources) * 48,
        "source_video_count": len({source["sequence_id"] for source in sources}),
        "release": {
            "release_id": RELEASE_ID, "dataset": "ChronoMagic", "license": "CC BY 4.0",
            "official_url": "https://huggingface.co/datasets/BestWishYsh/ChronoMagic",
            "upstream_revision": "381c7958895f40ae49ff2fd4060ae1fe9e5247f6",
        },
        "audit_records": {
            "full_media": _record(args.full_audit, "config/chronomagic_full_audit.json"),
            "window_selection": _record(args.window_audit, "config/chronomagic_window_audit.json"),
            "exact_window": _record(args.exact_audit, "config/chronomagic_exact_window_audit.json"),
            "materialized_frames": _record(args.frame_audit, "config/chronomagic_materialized_frame_audit.json"),
        },
        "sources": sources,
    }
    args.output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"sample_count": len(sources), "frame_count": len(sources) * 48}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
