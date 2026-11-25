#!/usr/bin/env python3
"""Strict structural, media, and temporal-semantics validation for Task_19."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from core import ValidationError, validate_sample
from src.pipeline.oops import RAW_ARCHIVE_URI, probe_video


def media_duration(video_path: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(video_path)],
        text=True,
        capture_output=True,
    )
    if result.returncode != 0:
        raise ValidationError(f"ffprobe failed for {video_path}: {result.stderr.strip()}")
    try:
        duration = float(json.loads(result.stdout)["format"]["duration"])
    except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise ValidationError(f"ffprobe returned no duration for {video_path}") from exc
    if duration <= 0:
        raise ValidationError(f"non-positive duration for {video_path}")
    return duration


def _number(mapping: dict[str, Any], key: str) -> float:
    value = mapping.get(key)
    if not isinstance(value, (int, float)):
        raise ValidationError(f"metadata {key!r} must be numeric")
    return float(value)


def validate_task19_sample(
    sample_dir: Path, *, expected_commit: str | None = None
) -> dict[str, float]:
    validate_sample(
        sample_dir,
        exact=True,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("schema_version") != "1.2":
        raise ValidationError("wrong or missing schema_version")
    if metadata.get("task", {}).get("id") != "Task_19":
        raise ValidationError("Task_19 metadata.task.id is required")
    if metadata.get("task", {}).get("name") != "oops_reverse_video":
        raise ValidationError("Task_19 metadata.task.name is required")
    optional = metadata.get("optional")
    if not isinstance(optional, dict):
        raise ValidationError("metadata.optional must be an object")
    if optional.get("direction") != "after_to_before":
        raise ValidationError("Task_19 must declare after_to_before direction")

    transition = optional.get("transition")
    event = optional.get("event")
    input_segment = optional.get("input_segment")
    target_segment = optional.get("target_segment")
    if not all(isinstance(value, dict) for value in (transition, event, input_segment, target_segment)):
        raise ValidationError("transition/event/input_segment/target_segment must be metadata objects")

    t = _number(transition, "time_seconds")
    epsilon = 1e-5
    input_start, input_end = _number(input_segment, "start_seconds"), _number(input_segment, "end_seconds")
    target_start, target_end = _number(target_segment, "start_seconds"), _number(target_segment, "end_seconds")
    event_start, event_end = _number(event, "source_start_seconds"), _number(event, "source_end_seconds")
    if not isinstance(event.get("event_id"), str) or not event["event_id"].strip():
        raise ValidationError("event.event_id must be a non-empty string")
    if event.get("window_provenance") not in {
        "reviewed_event_manifest", "annotation_scene_partition"
    }:
        raise ValidationError("event window has unsupported provenance")
    if event.get("start_boundary_kind") not in {
        "reviewed_manifest", "source_start", "scene_cut", "annotation_midpoint"
    }:
        raise ValidationError("event start boundary kind is missing or unsupported")
    if event.get("end_boundary_kind") not in {
        "reviewed_manifest", "source_end", "scene_cut", "annotation_midpoint"
    }:
        raise ValidationError("event end boundary kind is missing or unsupported")
    if event_start < -epsilon or event_end <= event_start:
        raise ValidationError("event window must be a positive source interval")
    if not event_start < t < event_end:
        raise ValidationError("transition does not lie strictly inside its event window")
    if input_segment.get("role") != "after_consequence":
        raise ValidationError("input_video must be the after_consequence segment")
    if target_segment.get("role") != "before_antecedent":
        raise ValidationError("target_video must be the before_antecedent segment")
    if target_start < -epsilon or target_end > t + epsilon or target_end <= target_start:
        raise ValidationError("target bounds do not lie before the transition")
    if input_start < t - epsilon or input_end <= input_start:
        raise ValidationError("input bounds do not lie after the transition")
    if target_end > input_start + epsilon:
        raise ValidationError("input and target temporal ranges overlap")
    if target_start < event_start - epsilon or input_end > event_end + epsilon:
        raise ValidationError("sample intervals exceed their isolated event window")

    source_video = optional.get("source_video")
    if not isinstance(source_video, dict):
        raise ValidationError("optional.source_video must be an object")
    source_path = source_video.get("video_path")
    if not isinstance(source_path, str) or not source_path or Path(source_path).is_absolute():
        raise ValidationError("optional.source_video.video_path must be a non-empty relative path")
    source_uri = metadata["source"].get("uri")
    if not isinstance(source_uri, str) or not source_uri.startswith(RAW_ARCHIVE_URI + "#"):
        raise ValidationError("metadata.source.uri must identify the preserved Raw archive member")
    annotation_source = source_video.get("annotation_source")
    if isinstance(annotation_source, str) and annotation_source.startswith("official_"):
        review = optional.get("person_content_review")
        if not isinstance(review, dict) or review.get("disposition") != "retain_internal":
            raise ValidationError(
                "official Task_19 media requires retain_internal person-content disposition"
            )
        if not isinstance(review.get("review_version"), str) or not review["review_version"].strip():
            raise ValidationError("person-content review_version must be non-empty")

    for role in ("input", "target"):
        observed = probe_video(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        if (declared["width"], declared["height"], declared["num_frames"]) != (
            observed.width,
            observed.height,
            observed.num_frames,
        ):
            raise ValidationError(f"metadata media facts do not match {role}_video.mp4")
        if abs(float(declared["fps"]) - observed.fps) > 0.01:
            raise ValidationError(f"metadata FPS does not match {role}_video.mp4")

    return {
        "input_duration_seconds": media_duration(sample_dir / "input_video.mp4"),
        "target_duration_seconds": media_duration(sample_dir / "target_video.mp4"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate generated Task_19 sample directories")
    parser.add_argument("--dataset-root", required=True, type=Path)
    parser.add_argument(
        "--expected-commit",
        default=None,
        help="required for formal Validation/Full verification; exact 40-character generation SHA",
    )
    args = parser.parse_args()
    if not args.dataset_root.is_dir():
        parser.error(f"dataset root does not exist: {args.dataset_root}")
    candidates = sorted(path for path in args.dataset_root.iterdir() if path.is_dir())
    if not candidates:
        print("ERROR: no sample directories found", file=sys.stderr)
        return 1

    errors: list[dict[str, str]] = []
    durations: list[dict[str, float]] = []
    for sample_dir in candidates:
        try:
            durations.append(
                validate_task19_sample(sample_dir, expected_commit=args.expected_commit)
            )
        except (OSError, ValidationError, subprocess.SubprocessError) as exc:
            errors.append({"sample": sample_dir.name, "error": str(exc)})
    print(json.dumps({"checked": len(candidates), "valid": len(durations), "errors": errors}, indent=2))
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
