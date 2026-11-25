#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
from fractions import Fraction
from pathlib import Path

TASK_ID = "Task_696"
TASK_NAME = "instruction_conditioned_procedural_execution_outcome_continuation"
HALF_WINDOW_FRAMES = 180
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}


def canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def natural_recording_key(value: str) -> tuple:
    parts = value.split("_")
    return tuple((0, int(part)) if part.isdigit() else (1, part) for part in parts)


def main() -> int:
    parser = argparse.ArgumentParser(description="Build the frozen Task 696 candidate inventory")
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--error-annotations", type=Path, required=True)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    annotations = json.loads(args.annotations.read_text(encoding="utf-8"))
    error_rows = json.loads(args.error_annotations.read_text(encoding="utf-8"))
    error_by_step: dict[tuple[str, int], dict] = {}
    for recording in error_rows:
        recording_id = str(recording["recording_id"])
        for ordinal, step in enumerate(recording.get("step_annotations", [])):
            error_by_step[(recording_id, ordinal)] = step
    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    sources_payload = json.loads(args.source_manifest.read_text(encoding="utf-8"))
    sources = {str(row["recording_id"]): row for row in sources_payload["videos"]}
    split_for: dict[str, str] = {}
    for split in ("train", "val", "test"):
        for recording_id in splits[split]:
            recording_id = str(recording_id)
            if recording_id in split_for:
                raise ValueError(f"recording appears in multiple splits: {recording_id}")
            split_for[recording_id] = split

    rejected: dict[str, int] = {}
    staged = []
    for recording_id, recording in annotations.items():
        recording_id = str(recording_id)
        if recording_id not in split_for:
            raise ValueError(f"recording missing from official split: {recording_id}")
        if recording_id not in sources:
            raise ValueError(f"recording missing from source manifest: {recording_id}")
        source = sources[recording_id]
        fps = Fraction(int(source["fps_numerator"]), int(source["fps_denominator"]))
        source_frames = int(source["num_frames"])
        for step_ordinal, step in enumerate(recording.get("steps", [])):
            try:
                start_seconds = float(step["start_time"])
                end_seconds = float(step["end_time"])
            except (KeyError, TypeError, ValueError):
                rejected["invalid_annotation_time"] = rejected.get("invalid_annotation_time", 0) + 1
                continue
            if not (math.isfinite(start_seconds) and math.isfinite(end_seconds) and start_seconds >= 0 and end_seconds > start_seconds):
                rejected["missing_or_invalid_step"] = rejected.get("missing_or_invalid_step", 0) + 1
                continue
            start_frame = math.ceil(start_seconds * fps)
            end_frame = min(source_frames, math.floor(end_seconds * fps))
            boundary = (start_frame + end_frame) // 2
            if boundary - start_frame < HALF_WINDOW_FRAMES or end_frame - boundary < HALF_WINDOW_FRAMES:
                rejected["insufficient_adjacent_context"] = rejected.get("insufficient_adjacent_context", 0) + 1
                continue
            instruction = " ".join(str(step.get("description", "")).strip().split())
            if not instruction:
                rejected["empty_instruction"] = rejected.get("empty_instruction", 0) + 1
                continue
            error_step = error_by_step.get((recording_id, step_ordinal))
            if error_step is None or int(error_step["step_id"]) != int(step["step_id"]):
                raise ValueError(f"error annotation alignment mismatch: {recording_id} step {step_ordinal}")
            error_categories = sorted({str(item.get("tag", "")).strip() for item in error_step.get("errors", []) if str(item.get("tag", "")).strip()})
            has_errors = bool(step.get("has_errors", False))
            if has_errors != bool(error_categories):
                raise ValueError(f"has_errors/category mismatch: {recording_id} step {step_ordinal}")
            staged.append({
                "split": split_for[recording_id],
                "recording_id": recording_id,
                "step_ordinal": step_ordinal,
                "step_id": int(step["step_id"]),
                "instruction": instruction,
                "activity_id": int(recording["activity_id"]),
                "activity_name": str(recording["activity_name"]),
                "person_id": str(recording["person_id"]),
                "environment_id": str(recording["environment"]),
                "has_errors": has_errors,
                "error_categories": error_categories,
                "annotation_start_seconds": start_seconds,
                "annotation_end_seconds": end_seconds,
                "window_start_frame": boundary - HALF_WINDOW_FRAMES,
                "boundary_frame": boundary,
                "window_end_frame": boundary + HALF_WINDOW_FRAMES,
                "source_num_frames": source_frames,
                "fps_numerator": fps.numerator,
                "fps_denominator": fps.denominator,
                "source_member": str(source["member"]),
                "source_uri": str(source["s3_uri"]),
                "source_version_id": str(source["version_id"]),
                "source_sha256": str(source["sha256"]),
                "source_bytes": int(source["bytes"]),
            })

    staged.sort(key=lambda row: (SPLIT_ORDER[row["split"]], natural_recording_key(row["recording_id"]), row["step_ordinal"]))
    candidates = []
    for index, row in enumerate(staged):
        candidates.append({
            "index": index,
            "sample_id": f"{TASK_ID}_{TASK_NAME}_{index:09d}",
            **row,
        })
    payload = {
        "schema_version": "task696-candidate-inventory/1",
        "task": {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"},
        "annotations_revision": "a8a920a3293c4db27099a20ddbe3a3a9be1283e3",
        "split_policy": "publisher person_data_split_combined",
        "window_policy": {"input_frames": 180, "target_frames": 180, "boundary": "midpoint of publisher step interval"},
        "source_manifest_sha256": hashlib.sha256(args.source_manifest.read_bytes()).hexdigest(),
        "candidate_count": len(candidates),
        "error_candidate_count": sum(row["has_errors"] for row in candidates),
        "split_counts": {split: sum(row["split"] == split for row in candidates) for split in ("train", "val", "test")},
        "rejected_counts": dict(sorted(rejected.items())),
        "candidates": candidates,
    }
    payload["inventory_digest"] = hashlib.sha256(canonical_json(payload)).hexdigest()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: payload[key] for key in ("candidate_count", "error_candidate_count", "split_counts", "rejected_counts", "inventory_digest")}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
