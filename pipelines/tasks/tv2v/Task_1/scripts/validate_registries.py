#!/usr/bin/env python3
"""Validate Task_1 source/profile registry consistency without reading S3."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path}: root must be an object")
    return value


def profile_number(profile_id: str) -> int:
    if not re.fullmatch(r"M-\d{3}", profile_id):
        raise ValueError(f"invalid profile_id: {profile_id}")
    return int(profile_id.removeprefix("M-"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--source-registry",
        type=Path,
        default=TASK_ROOT / "source_registry.draft.json",
    )
    parser.add_argument(
        "--profile-registry",
        type=Path,
        default=TASK_ROOT / "profile_registry.json",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    sources = load_json(args.source_registry)
    profiles = load_json(args.profile_registry)
    source_rows = sources["source_families"]
    profile_rows = profiles["profiles"]
    source_ids = [row["source_id"] for row in source_rows]
    profile_ids = [row["profile_id"] for row in profile_rows]
    blockers: list[str] = []

    if len(source_ids) != len(set(source_ids)):
        blockers.append("duplicate source_id")
    if len(profile_ids) != len(set(profile_ids)):
        blockers.append("duplicate profile_id")
    try:
        numeric_order = [profile_number(profile_id) for profile_id in profile_ids]
    except ValueError as error:
        blockers.append(str(error))
        numeric_order = []
    if numeric_order and numeric_order != sorted(numeric_order):
        blockers.append("profiles are not in numeric profile_id order")

    declared_source_count = int(sources["task"]["physical_source_family_count"])
    declared_profile_count = int(sources["task"]["legacy_profile_count"])
    if len(source_rows) != declared_source_count:
        blockers.append("source registry family count does not match task declaration")
    if len(profile_rows) != declared_profile_count:
        blockers.append("profile count does not match source registry task declaration")
    if profiles["task"]["source_family_count"] != declared_source_count:
        blockers.append("profile registry source count does not match source registry")
    if profiles["task"]["profile_count"] != declared_profile_count:
        blockers.append("profile registry profile count does not match source registry")

    expected_profile_sources = {
        row["profile_id"]: row["source_id"] for row in profile_rows
    }
    declared_profile_sources: dict[str, str] = {}
    for source in source_rows:
        for profile_id in source["legacy_profiles"]:
            previous = declared_profile_sources.setdefault(profile_id, source["source_id"])
            if previous != source["source_id"]:
                blockers.append(f"{profile_id} is assigned to multiple source families")
    if expected_profile_sources != declared_profile_sources:
        blockers.append("profile-to-source mappings differ between registries")

    known_sources = set(source_ids)
    allowed_modes = {
        "static_labeled_frame",
        "sparse_labeled_frame",
        "dicom_series_window",
        "nifti_volume_window",
        "case_slice_stack",
        "merged_subtask_case_slice_stack",
        "nifti_cardiac_frame",
    }
    for profile in profile_rows:
        profile_id = profile["profile_id"]
        if profile["source_id"] not in known_sources:
            blockers.append(f"{profile_id} references unknown source_id")
        if profile["candidate_mode"] not in allowed_modes:
            blockers.append(f"{profile_id} has unsupported candidate_mode")
        if not str(profile.get("prompt", "")).strip():
            blockers.append(f"{profile_id} has an empty prompt")
        labels = profile.get("labels")
        if not isinstance(labels, list) or not labels:
            blockers.append(f"{profile_id} has no labels")
            continue
        label_names: set[str] = set()
        for label in labels:
            name = label.get("name")
            if not name or name in label_names:
                blockers.append(f"{profile_id} has an empty or duplicate label name")
            label_names.add(name)
            color = label.get("color_rgb")
            if (
                not isinstance(color, list)
                or len(color) != 3
                or any(not isinstance(channel, int) or not 0 <= channel <= 255 for channel in color)
            ):
                blockers.append(f"{profile_id}/{name} has invalid color_rgb")

    source_exclusions = {
        row["profile_id"] for row in sources["task"]["excluded_legacy_profiles"]
    }
    profile_exclusions = {
        row["profile_id"] for row in profiles["excluded_profiles"]
    }
    if source_exclusions != profile_exclusions:
        blockers.append("excluded profile IDs differ between registries")

    report = {
        "schema_version": "tv2v-registry-validation/0.1",
        "validation_date": "2026-07-26",
        "task_id": "Task_1_medical_segmentation",
        "source_count": len(source_rows),
        "profile_count": len(profile_rows),
        "profile_ids": profile_ids,
        "source_ids": source_ids,
        "blockers": sorted(set(blockers)),
        "status": "PASS" if not blockers else "BLOCK",
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if blockers:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
