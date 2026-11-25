#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import validate_sample_directory
from core.sample import probe_video, sha256_file, verify_full_decode_and_pts
from src.pipeline.generator import TASK_PREFIX


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit canonical Task 341 RV2V samples")
    parser.add_argument("sample_root", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int, default=8)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    directories = sorted(path for path in args.sample_root.iterdir() if path.is_dir())
    if len(directories) != args.expected_count:
        raise ValueError(f"expected {args.expected_count} sample directories, found {len(directories)}")
    records = []
    fingerprints: set[str] = set()
    source_episode_ids: set[str] = set()
    aggregate_magnitude_colors = {"SMALL": 0, "MEDIUM": 0, "LARGE": 0}
    for index, directory in enumerate(directories, start=1):
        expected_id = f"{TASK_PREFIX}_{index:09d}"
        if directory.name != expected_id:
            raise ValueError(f"non-canonical or non-contiguous sample ID: {directory.name}")
        contract = validate_sample_directory(directory, expected_commit=args.expected_commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        optional = metadata["optional"]
        if optional["reference_role"] != "same_sample_synchronized_telemetry_plus_independent_synthetic_style":
            raise ValueError("Reference semantic role drift")
        expected_reference_roles = {
            "reference/01_synchronized_telemetry.mp4":
                "same_sample_time_aligned_command_and_measured_data",
            "reference/02_annotation_style.mp4":
                "synthetic_presentation_grammar_and_fixed_thresholds_only",
        }
        if optional.get("reference_roles") != expected_reference_roles:
            raise ValueError("Reference data/style roles are missing or ambiguous")
        if optional.get("input_role") != "rgb_only_no_command_or_measured_charts":
            raise ValueError("Input is not certified RGB-only")
        if optional["raw_physical_timestamp_certificate"] is not True:
            raise ValueError("formal sample lacks Raw physical timestamp certification")
        if optional.get("alignment_is_causal_no_future") is not True:
            raise ValueError("formal sample lacks causal no-future alignment")
        if not (
            len(optional.get("command_step_indices", []))
            == len(optional.get("measured_step_indices", []))
            == optional["frame_count"]
        ):
            raise ValueError("timestamp-aligned step-index inventory is incomplete")
        timestamp_alignment = optional.get("raw_timestamp_alignment", {})
        for key in ("selected_camera_after_command_ms", "selected_camera_after_measurement_ms"):
            if timestamp_alignment.get(key, {}).get("min", -1) < 0:
                raise ValueError("timestamp alignment contains a future value")
        color_counts = optional["magnitude_color_panel_counts"]
        if (
            set(color_counts) != set(aggregate_magnitude_colors)
            or sum(color_counts.values()) != optional["frame_count"] * 8
        ):
            raise ValueError("magnitude-color counts must cover all eight panels in every frame")
        if any(value <= 0 for value in color_counts.values()):
            raise ValueError("each selected sample must show SMALL, MEDIUM, and LARGE magnitude")
        color_audit = optional.get("magnitude_color_audit", {})
        if color_audit.get("monotonic") is not True or color_audit.get("sign_ignored") is not True:
            raise ValueError("magnitude colors are not certified monotonic and sign-independent")
        ranges = color_audit.get("ranges", {})
        if not (
            ranges["SMALL"]["max"] <= ranges["MEDIUM"]["min"]
            and ranges["MEDIUM"]["max"] <= ranges["LARGE"]["min"]
        ):
            raise ValueError("a larger displayed magnitude has a lower-severity color")
        thresholds = optional.get("magnitude_thresholds", {})
        if thresholds.get("per_channel") != {
            name: {"small_max": 0.025, "medium_max": 0.06}
            for name in ("J1", "J2", "J3", "J4", "J5", "J6", "J7", "GRIP")
        }:
            raise ValueError("fixed per-channel thresholds are missing or differ")
        for key, value in color_counts.items():
            aggregate_magnitude_colors[key] += value
        if optional["render_audit"]["raw_bottom_rgb_mae_input_vs_target"] != 0.0:
            raise ValueError("Input/Target raw RGB region differs")
        if optional["render_audit"].get("raw_input_chart_band_max_unique_colors") != 1:
            raise ValueError("Input chart band is not blank RGB-only conditioning space")
        if optional["render_audit"].get("model_visible_telemetry_reference") is not True:
            raise ValueError("model-visible telemetry Reference is not certified")
        frame_count = optional["frame_count"]
        media_records = {}
        for role, path in {
            "telemetry_reference": directory / "reference" / "01_synchronized_telemetry.mp4",
            "style_reference": directory / "reference" / "02_annotation_style.mp4",
            "input": directory / "input_video.mp4",
            "target": directory / "target_video.mp4",
        }.items():
            observed = probe_video(path)
            verify_full_decode_and_pts(path, frame_count)
            if (observed["width"], observed["height"], observed["fps"], observed["num_frames"]) != (
                960, 720, 15, frame_count,
            ):
                raise ValueError(f"media contract mismatch: {path}")
            if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
                raise ValueError(f"media codec mismatch: {path}")
            media_records[role] = observed
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError("duplicate sample fingerprint")
        source_episode_id = metadata["source"]["sample_id"]
        if source_episode_id in source_episode_ids:
            raise ValueError("duplicate source episode")
        fingerprints.add(fingerprint)
        source_episode_ids.add(source_episode_id)
        records.append({
            "sample_id": directory.name,
            "sample_fingerprint": fingerprint,
            "contract": contract,
            "media": media_records,
            "files": {
                path.relative_to(directory).as_posix(): {
                    "bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
                for path in sorted(directory.rglob("*")) if path.is_file()
            },
        })
    result = {
        "schema": "task341-gate-b-validation-audit/2",
        "status": "formal-validation-ready-for-create-only-s3-readback",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "payload_object_count": len(records) * 6,
        "coverage": {
            "distinct_source_episodes": len(source_episode_ids),
            "magnitude_color_panels": aggregate_magnitude_colors,
            "strata": [
                "reference-synchronized-telemetry", "reference-style-only",
                "rgb-only-input", "real-droid-rgb", "raw-timestamp-aligned",
                "SMALL", "MEDIUM", "LARGE",
            ],
        },
        "records": records,
        "valid": True,
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
