#!/usr/bin/env python3
"""Fully decode and audit one exact Task 329 Validation selection."""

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
    DECODED_DIFFERENCE_CHANNEL_THRESHOLD, DECODED_DIFFERENCE_MAX_FRACTION,
    EXPECTED_CANDIDATES, OUTPUT_FRAMES, OUTPUT_HEIGHT, OUTPUT_WIDTH, PROMPT, RAW_S3_URI,
    SOURCE_REVISION, TASK_ID, TASK_NAME, TRACKING_DIFFERENCE_THRESHOLD,
    TRACKING_MIN_PIXELS, TRACKING_MOTION_WINDOW, TRACKING_SMOOTHING_PASSES,
    VISUAL_DIRECTION_WINDOW, MIN_VISUAL_ARROW_LENGTH, ZERO_VECTOR_EPSILON,
)
from src.pipeline.motion import friction_level, uniform_indices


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
        metadata = [next(reader) for reader in readers]
        if metadata[0]["size"] != metadata[1]["size"]:
            raise ValueError("decoded Input/Target size differs")
        frames = changed = total = 0
        for left_raw, right_raw in zip(*readers):
            left = np.frombuffer(left_raw, dtype=np.uint8)
            right = np.frombuffer(right_raw, dtype=np.uint8)
            if left.shape != right.shape:
                raise ValueError("decoded frame byte shape differs")
            changed += int(
                np.count_nonzero(
                    np.abs(left.astype(np.int16) - right.astype(np.int16))
                    >= DECODED_DIFFERENCE_CHANNEL_THRESHOLD
                )
            )
            total += int(left.size)
            frames += 1
        fraction = changed / total if total else 0.0
        if (
            frames != OUTPUT_FRAMES
            or not 0.0 < fraction < DECODED_DIFFERENCE_MAX_FRACTION
        ):
            raise ValueError("decoded overlay difference is absent or excessive")
        return {
            "decoded_frames": frames,
            "changed_channel_threshold": DECODED_DIFFERENCE_CHANNEL_THRESHOLD,
            "changed_channel_values_at_or_above_threshold": changed,
            "total_channel_values": total,
            "changed_channel_fraction": fraction,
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
        path.name for path in args.samples_dir.iterdir()
        if path.is_dir() and not path.name.startswith("_")
    )
    if sorted(expected_ids) != observed_ids:
        raise ValueError("sample directory set differs from selected ordinals")
    records = []
    payload_bytes = 0
    fingerprints: set[str] = set()
    splits: set[str] = set()
    source_kinds: set[str] = set()
    levels: set[str] = set()
    for ordinal, sample_id in zip(ordinals, expected_ids):
        directory = args.samples_dir / sample_id
        metadata = validate_sample(directory, args.expected_commit, sample_id)
        if (directory / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"Prompt drift: {sample_id}")
        if metadata["source"]["uri"].startswith(RAW_S3_URI) is False:
            raise ValueError(f"source URI differs: {sample_id}")
        optional = metadata["optional"]
        coefficient = float(optional["friction_coefficient"])
        level = str(optional["friction_level"])
        if level != friction_level(coefficient):
            raise ValueError(f"friction level differs: {sample_id}")
        if optional.get("source_revision") != SOURCE_REVISION:
            raise ValueError(f"source revision differs: {sample_id}")
        if optional.get("frame_selection") != "uniform_complete_clip_round_half_to_even":
            raise ValueError(f"frame selection policy differs: {sample_id}")
        expected_tracking = (
            f"denoised_rgb_vs_red2_object_mask_threshold_{TRACKING_DIFFERENCE_THRESHOLD}"
        )
        expected_estimator = (
            f"zero_phase_local_linear_passes_{TRACKING_SMOOTHING_PASSES}_plus_"
            f"local_quadratic_window_{TRACKING_MOTION_WINDOW}"
        )
        if optional.get("motion_tracking") != expected_tracking:
            raise ValueError(f"motion tracking policy differs: {sample_id}")
        if optional.get("motion_estimator") != expected_estimator:
            raise ValueError(f"motion estimator differs: {sample_id}")
        expected_visualization = (
            f"semantic_magnitude_plus_local_direction_window_{VISUAL_DIRECTION_WINDOW}_"
            f"minimum_arrow_{MIN_VISUAL_ARROW_LENGTH:g}px_clip_resolved_real_motion_"
            "exact_zero_V0_A0"
        )
        if optional.get("motion_visualization_policy") != expected_visualization:
            raise ValueError(f"motion visualization policy differs: {sample_id}")
        if optional.get("motion_anchor_policy") != (
            "nearest_current_object_mask_pixel_to_smoothed_center"
        ):
            raise ValueError(f"motion anchor policy differs: {sample_id}")
        if int(optional.get("minimum_tracking_mask_pixels", 0)) < TRACKING_MIN_PIXELS:
            raise ValueError(f"motion tracking mask is too small: {sample_id}")
        if "contact_proxy" in optional:
            raise ValueError(f"retired contact proxy remains in metadata: {sample_id}")
        velocity_arrows = int(optional.get("velocity_arrow_frame_count", -1))
        velocity_zeros = int(optional.get("velocity_zero_marker_frame_count", -1))
        acceleration_arrows = int(optional.get("acceleration_arrow_frame_count", -1))
        acceleration_zeros = int(optional.get("acceleration_zero_marker_frame_count", -1))
        if velocity_arrows + velocity_zeros != OUTPUT_FRAMES:
            raise ValueError(f"velocity render-state count differs: {sample_id}")
        if acceleration_arrows + acceleration_zeros != OUTPUT_FRAMES:
            raise ValueError(f"acceleration render-state count differs: {sample_id}")
        if float(optional["max_speed"]) > ZERO_VECTOR_EPSILON and velocity_arrows == 0:
            raise ValueError(f"nonzero speed lacks a visible arrow: {sample_id}")
        if (
            float(optional["max_acceleration"]) > ZERO_VECTOR_EPSILON
            and acceleration_arrows == 0
        ):
            raise ValueError(f"nonzero acceleration lacks a visible arrow: {sample_id}")
        source_count = int(optional["source_frame_count"])
        if optional.get("selected_frame_indices") != uniform_indices(source_count, OUTPUT_FRAMES):
            raise ValueError(f"selected source frames differ: {sample_id}")
        times = optional.get("selected_source_times_seconds")
        if not isinstance(times, list) or len(times) != OUTPUT_FRAMES:
            raise ValueError(f"selected source times differ: {sample_id}")
        expected_output_fps = (
            (OUTPUT_FRAMES - 1)
            * float(optional["source_fps"])
            / (source_count - 1)
        )
        if abs(float(optional["output_fps_requested"]) - expected_output_fps) > 1e-9:
            raise ValueError(f"output timing differs: {sample_id}")
        for role in ("input", "target"):
            media = probe_video(directory / f"{role}_video.mp4")
            if (
                media["width"] != OUTPUT_WIDTH
                or media["height"] != OUTPUT_HEIGHT
                or media["num_frames"] != OUTPUT_FRAMES
            ):
                raise ValueError(f"media contract differs: {sample_id}/{role}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        fingerprints.add(fingerprint)
        text = json.dumps(metadata, ensure_ascii=False)
        for forbidden in ("/Users/", "/home/", "AKIA", "SECRET", "TOKEN"):
            if forbidden.lower() in text.lower():
                raise ValueError(f"forbidden metadata text: {forbidden}")
        files = {}
        for name in sorted(FILES):
            path = directory / name
            files[name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
            payload_bytes += path.stat().st_size
        difference = decoded_difference(
            directory / "input_video.mp4", directory / "target_video.mp4"
        )
        splits.add(metadata["source"]["split"])
        source_kinds.add(optional["source_kind"])
        levels.add(level)
        records.append(
            {
                "ordinal": ordinal,
                "sample_id": sample_id,
                "source": metadata["source"],
                "source_kind": optional["source_kind"],
                "friction_coefficient": coefficient,
                "friction_level": level,
                "motion_units": optional["motion_units"],
                "velocity_arrow_frame_count": velocity_arrows,
                "velocity_zero_marker_frame_count": velocity_zeros,
                "acceleration_arrow_frame_count": acceleration_arrows,
                "acceleration_zero_marker_frame_count": acceleration_zeros,
                "sample_fingerprint": fingerprint,
                "decoded_difference": difference,
                "files": files,
                "status": "PASS",
            }
        )
    if source_kinds != {"synthetic", "real"}:
        raise ValueError("Validation does not cover both source kinds")
    required_splits = {
        "synthetic_train", "synthetic_test1", "synthetic_test2", "real_train", "real_test"
    }
    if splits != required_splits:
        raise ValueError(f"Validation split coverage differs: {sorted(splits)}")
    report = {
        "schema_version": "task329-validation-audit/1",
        "task": f"{TASK_ID}_{TASK_NAME}",
        "expected_commit": args.expected_commit,
        "expected_full_units": EXPECTED_CANDIDATES,
        "selected_ordinals": ordinals,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "payload_bytes": payload_bytes,
        "metadata_1_2_count": len(records),
        "full_decode_video_count": len(records) * 2,
        "covered_splits": sorted(splits),
        "covered_source_kinds": sorted(source_kinds),
        "covered_friction_levels": sorted(levels),
        "all_samples_pass": True,
        "samples": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: report[key] for key in (
        "sample_count", "payload_object_count", "payload_bytes",
        "metadata_1_2_count", "full_decode_video_count", "covered_splits",
        "covered_friction_levels", "all_samples_pass",
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
