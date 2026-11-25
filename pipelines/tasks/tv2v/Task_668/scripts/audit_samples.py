#!/usr/bin/env python3
"""Audit Task_668 four-file outputs and task-specific alignment facts."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample
from src.pipeline import config


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    samples = []
    fingerprints = set()
    source_segments: dict[str, list[dict[str, object]]] = {}
    for directory in sorted(path for path in args.output_dir.iterdir() if path.is_dir()):
        metadata = validate_sample(directory, args.pipeline_commit, directory.name)
        if metadata["task"] != {"id": config.TASK_ID, "name": config.TASK_NAME, "modality": "v2v"}:
            raise ValueError(f"task identity differs: {directory.name}")
        left = {key: value for key, value in metadata["media"]["input"].items() if key != "file"}
        right = {key: value for key, value in metadata["media"]["target"].items() if key != "file"}
        if left != right:
            raise ValueError(f"Input/Target timing or geometry differs: {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate fingerprint: {directory.name}")
        fingerprints.add(fingerprint)
        dynamic_ids = metadata["optional"]["dynamic_labels_seen"]
        if not dynamic_ids or any(not 128 <= int(label) <= 255 for label in dynamic_ids):
            raise ValueError(f"dynamic ID evidence differs: {directory.name}")
        if metadata["optional"].get("overlayed_id_range") != [128, 255]:
            raise ValueError(f"overlay ID range differs: {directory.name}")
        color_ids = {int(label) for label in metadata["optional"]["identity_colors_rgb"]}
        if color_ids != {int(label) for label in dynamic_ids}:
            raise ValueError(f"overlay palette differs from dynamic IDs: {directory.name}")
        segmentation = metadata["optional"].get("frame_segmentation")
        expected_segmentation_keys = {
            "mode", "interval_convention", "source_total_frames", "segment_index",
            "segment_count", "start_frame", "end_frame_exclusive", "frame_count",
            "start_time_seconds", "end_time_seconds_exclusive", "tail_40_policy",
            "tail_merged",
        }
        if not isinstance(segmentation, dict) or set(segmentation) != expected_segmentation_keys:
            raise ValueError(f"Mode B segmentation metadata differs: {directory.name}")
        if segmentation["mode"] != "B" or segmentation["interval_convention"] != "zero_based_half_open":
            raise ValueError(f"Mode B identity differs: {directory.name}")
        if segmentation["tail_40_policy"] != "merge_previous_if_present":
            raise ValueError(f"Mode B tail policy differs: {directory.name}")
        if int(segmentation["frame_count"]) != int(metadata["media"]["input"]["num_frames"]):
            raise ValueError(f"Mode B media frame count differs: {directory.name}")
        source_key = metadata["source"]["sample_id"].split("#frames=", 1)[0]
        source_segments.setdefault(source_key, []).append(segmentation)
        samples.append({
            "sample_id": directory.name,
            "source_sample_id": metadata["source"]["sample_id"],
            "stratum": metadata["optional"]["selection_stratum"],
            "frames": metadata["media"]["input"]["num_frames"],
            "fps": metadata["media"]["input"]["fps"],
            "width": metadata["media"]["input"]["width"],
            "height": metadata["media"]["input"]["height"],
            "dynamic_ids": dynamic_ids,
            "frame_segmentation": segmentation,
            "input_sha256": sha256_file(directory / "input_video.mp4"),
            "target_sha256": sha256_file(directory / "target_video.mp4"),
            "prompt_sha256": sha256_file(directory / "prompt.txt"),
            "metadata_sha256": sha256_file(directory / "metadata.json"),
        })
    for source_key, segments in source_segments.items():
        ordered = sorted(segments, key=lambda item: int(item["segment_index"]))
        expected_count = int(ordered[0]["segment_count"])
        if len(ordered) != expected_count or [int(item["segment_index"]) for item in ordered] != list(range(expected_count)):
            raise ValueError(f"Mode B segment membership differs: {source_key}")
        if int(ordered[0]["start_frame"]) != 0:
            raise ValueError(f"Mode B source does not start at frame zero: {source_key}")
        for index in range(len(ordered) - 1):
            left, right = ordered[index], ordered[index + 1]
            if int(left["end_frame_exclusive"]) != int(right["start_frame"]):
                raise ValueError(f"Mode B source has a gap or overlap: {source_key}")
        if int(ordered[-1]["end_frame_exclusive"]) != int(ordered[0]["source_total_frames"]):
            raise ValueError(f"Mode B source is not completely covered: {source_key}")
    report = {
        "schema_version": "task668-gate-b-audit/1",
        "status": "PASS",
        "sample_count": len(samples),
        "payload_object_count": len(samples) * 4,
        "total_frames": sum(sample["frames"] for sample in samples),
        "unique_fingerprint_count": len(fingerprints),
        "segmentation_mode": "B",
        "source_sample_count": len(source_segments),
        "fewer_than_10_frames_excluded": 0,
        "samples": samples,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
