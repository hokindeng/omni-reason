#!/usr/bin/env python3
"""Fully decode and audit one local Task 221 Validation selection."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import FILES, probe_video, validate_sample
from src.pipeline.config import (
    DISPLAY_SIZE, FPS, FRAME_COUNT, MARKER_EDGE_MARGIN_SOURCE_PIXELS, PROMPT,
    SOURCE_QUALITY_CENSUS_DIGEST, SOURCE_QUALITY_RGB_MAX_THRESHOLD,
    TASK_ID, TASK_NAME, VISIBILITY_THRESHOLD,
)
from src.pipeline.pipeline import LABEL_LEADER_WIDTH_OUTPUT_PIXELS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def decoded_difference(input_path: Path, target_path: Path) -> dict[str, Any]:
    readers = [
        imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
        for path in (input_path, target_path)
    ]
    try:
        metas = [next(reader) for reader in readers]
        if metas[0]["size"] != metas[1]["size"]:
            raise ValueError("decoded Input/Target dimensions differ")
        changed = total = frames = 0
        for input_frame, target_frame in zip(*readers):
            left = np.frombuffer(input_frame, dtype=np.uint8)
            right = np.frombuffer(target_frame, dtype=np.uint8)
            if left.shape != right.shape:
                raise ValueError("decoded Input/Target frame byte shapes differ")
            changed += int(np.count_nonzero(left != right))
            total += int(left.size)
            frames += 1
        if frames != FRAME_COUNT or total <= 0 or changed <= 0:
            raise ValueError("decoded Input/Target difference invariant failed")
        return {
            "decoded_frames": frames,
            "changed_channel_values": changed,
            "total_channel_values": total,
            "changed_channel_fraction": changed / total,
        }
    finally:
        for reader in readers:
            reader.close()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--ordinals", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ordinals = [int(value) for value in args.ordinals.split(",")]
    expected_ids = [f"{TASK_ID}_{TASK_NAME}_{value:09d}" for value in ordinals]
    observed_ids = sorted(
        path.name
        for path in args.samples_dir.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    if sorted(expected_ids) != observed_ids:
        raise ValueError("Validation sample directory set differs from exact selected ordinals")
    sample_records = []
    payload_bytes = 0
    for sample_id in expected_ids:
        directory = args.samples_dir / sample_id
        metadata = validate_sample(directory, args.expected_commit, sample_id)
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"Prompt drift: {sample_id}")
        for role in ("input", "target"):
            media = probe_video(directory / f"{role}_video.mp4")
            if (
                media["width"] != DISPLAY_SIZE
                or media["height"] != DISPLAY_SIZE
                or media["num_frames"] != FRAME_COUNT
                or abs(media["fps"] - FPS) > 1e-9
            ):
                raise ValueError(f"media contract mismatch: {sample_id}/{role}")
        diagnostics = metadata["optional"]["diagnostics"]
        source_quality = diagnostics.get("source_quality")
        if (
            not isinstance(source_quality, dict)
            or source_quality.get("rgb_max_threshold")
            != SOURCE_QUALITY_RGB_MAX_THRESHOLD
            or source_quality.get("full_source_census_digest")
            != SOURCE_QUALITY_CENSUS_DIGEST
            or not isinstance(source_quality.get("rgb_max"), int)
            or source_quality["rgb_max"] <= SOURCE_QUALITY_RGB_MAX_THRESHOLD
        ):
            raise ValueError(f"source-quality contract differs: {sample_id}")
        raw_projection_error = diagnostics[
            "median_projection_vs_visible_center_error_normalized"
        ]
        projection_error = (
            None if raw_projection_error is None else float(raw_projection_error)
        )
        projection_comparison_count = diagnostics.get(
            "projection_comparison_frame_count"
        )
        visible_object_frames = int(diagnostics["visible_object_frames"])
        segmentation_threshold_frames = int(
            diagnostics["segmentation_threshold_object_frames"]
        )
        edge_suppressed_frames = int(
            diagnostics["edge_margin_suppressed_object_frames"]
        )
        eligible_object_frames = int(
            diagnostics["annotation_eligible_object_frames"]
        )
        if (
            diagnostics.get("annotation_eligibility_source")
            != "official_per_frame_segmentation_pixel_count"
            or diagnostics.get("annotation_visibility_threshold_source_pixels")
            != VISIBILITY_THRESHOLD
            or diagnostics.get("annotation_center_edge_margin_source_pixels")
            != MARKER_EDGE_MARGIN_SOURCE_PIXELS
            or diagnostics.get("label_leader_width_output_pixels")
            != LABEL_LEADER_WIDTH_OUTPUT_PIXELS
            or segmentation_threshold_frames - edge_suppressed_frames
            != eligible_object_frames
            or visible_object_frames != eligible_object_frames
        ):
            raise ValueError(f"annotation-eligibility accounting differs: {sample_id}")
        if visible_object_frames > 0:
            if (
                projection_error is None
                or not math.isfinite(projection_error)
                or not isinstance(projection_comparison_count, int)
                or projection_comparison_count <= 0
            ):
                raise ValueError(f"projection diagnostic failed: {sample_id}")
            projection_status = "PASS_CANONICAL_CONVENTION_FINITE_DIAGNOSTIC"
        else:
            if projection_error is not None or projection_comparison_count != 0:
                raise ValueError(f"zero-eligible projection diagnostic differs: {sample_id}")
            projection_status = "NOT_APPLICABLE_NO_ELIGIBLE_OBJECTS"
        if diagnostics.get("projection_convention") != {
            "quaternion_order": "wxyz",
            "rotation_role": "camera_to_world",
            "sign_x": -1,
            "sign_y": 1,
        }:
            raise ValueError(f"canonical projection convention drift: {sample_id}")
        if (
            diagnostics.get("projection_convention_source")
            != "frozen_from_58782_reliable_full_census"
        ):
            raise ValueError(f"projection convention source drift: {sample_id}")
        if diagnostics.get("visible_center_unresolved_frame_count") != 0:
            raise ValueError(f"visible-center fallback left unresolved frames: {sample_id}")
        official_center_frames = diagnostics.get("visible_center_official_frame_count")
        fallback_center_frames = diagnostics.get("visible_center_fallback_frame_count")
        if (
            not isinstance(official_center_frames, int)
            or not isinstance(fallback_center_frames, int)
            or official_center_frames + fallback_center_frames
            != segmentation_threshold_frames
        ):
            raise ValueError(f"visible-center accounting differs: {sample_id}")
        assignments = diagnostics.get("display_id_assignments")
        if not isinstance(assignments, list) or not assignments:
            if visible_object_frames > 0:
                raise ValueError(f"display-ID assignments are missing: {sample_id}")
        display_ids = [item.get("display_id") for item in assignments]
        source_indices = [item.get("source_instance_index") for item in assignments]
        if display_ids != list(range(1, len(assignments) + 1)):
            raise ValueError(f"display IDs are not one-based continuous: {sample_id}")
        if len(source_indices) != len(set(source_indices)):
            raise ValueError(f"display IDs reuse a source instance: {sample_id}")
        ordering = []
        for item in assignments:
            frame_index = item.get("first_annotation_eligible_frame")
            center_xy = item.get("first_annotation_eligible_center_xy")
            source_index = item.get("source_instance_index")
            segmentation_pixels = item.get("first_visible_segmentation_pixels")
            edge_distance = item.get("first_center_edge_distance_source_pixels")
            if (
                not isinstance(frame_index, int)
                or not 0 <= frame_index < FRAME_COUNT
                or not isinstance(source_index, int)
                or source_index < 0
                or not isinstance(center_xy, list)
                or len(center_xy) != 2
                or not all(isinstance(value, (int, float)) for value in center_xy)
                or not all(math.isfinite(float(value)) for value in center_xy)
                or not isinstance(segmentation_pixels, int)
                or segmentation_pixels < VISIBILITY_THRESHOLD
                or not isinstance(edge_distance, (int, float))
                or not math.isfinite(float(edge_distance))
                or float(edge_distance) < MARKER_EDGE_MARGIN_SOURCE_PIXELS
            ):
                raise ValueError(f"invalid display-ID assignment: {sample_id}")
            ordering.append(
                (frame_index, float(center_xy[0]), float(center_xy[1]), source_index)
            )
        if ordering != sorted(ordering):
            raise ValueError(f"display-ID first-appearance order drift: {sample_id}")
        optional = metadata["optional"]
        if (
            optional.get("renderer") != "task221-velocity-overlay-v1.4.0"
            or optional.get("source_quality_filter") != source_quality
            or optional.get("annotation_eligibility_source")
            != "official_per_frame_segmentation_pixel_count"
            or optional.get("visibility_threshold_source_pixels")
            != VISIBILITY_THRESHOLD
            or optional.get("marker_edge_margin_source_pixels")
            != MARKER_EDGE_MARGIN_SOURCE_PIXELS
            or optional.get("label_leader_width_output_pixels")
            != LABEL_LEADER_WIDTH_OUTPUT_PIXELS
        ):
            raise ValueError(f"renderer version drift: {sample_id}")
        metadata_text = json.dumps(metadata, ensure_ascii=False)
        for forbidden in ("/Users/", "/home/", "/data/", "AKIA", "SECRET", "TOKEN"):
            if forbidden.lower() in metadata_text.lower():
                raise ValueError(f"forbidden transient/sensitive metadata text: {forbidden}")
        files = {}
        for name in sorted(FILES):
            path = directory / name
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            payload_bytes += path.stat().st_size
        sample_records.append(
            {
                "sample_id": sample_id,
                "source": metadata["source"],
                "source_ordinal": optional["source_ordinal"],
                "source_quality": source_quality,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "projection_error_normalized": projection_error,
                "projection_status": projection_status,
                "projection_comparison_frame_count": projection_comparison_count,
                "visible_object_frames": visible_object_frames,
                "segmentation_threshold_object_frames": segmentation_threshold_frames,
                "edge_margin_suppressed_object_frames": edge_suppressed_frames,
                "annotation_eligible_object_frames": eligible_object_frames,
                "display_id_count": len(assignments),
                "visible_center_official_frame_count": official_center_frames,
                "visible_center_fallback_frame_count": fallback_center_frames,
                "display_id_policy": (
                    "first segmentation-and-edge-eligible frame; same-frame center x then y"
                ),
                "decoded_difference": decoded_difference(
                    directory / "input_video.mp4", directory / "target_video.mp4"
                ),
                "files": files,
                "status": "PASS",
            }
        )
    report = {
        "schema_version": "task221-validation-audit/2",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "expected_commit": args.expected_commit,
        "selected_ordinals": ordinals,
        "sample_count": len(sample_records),
        "payload_object_count": len(sample_records) * 4,
        "payload_bytes": payload_bytes,
        "metadata_1_2_count": len(sample_records),
        "full_decode_video_count": len(sample_records) * 2,
        "all_samples_pass": True,
        "samples": sample_records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "sample_count", "payload_object_count", "payload_bytes",
        "metadata_1_2_count", "full_decode_video_count", "all_samples_pass",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
