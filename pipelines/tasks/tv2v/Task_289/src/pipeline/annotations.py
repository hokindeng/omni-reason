"""Assembly101 annotation parsing and exact state-run construction."""

from __future__ import annotations

import csv
import hashlib
from collections import defaultdict
from pathlib import Path
from typing import Any

from .config import EGO_VIEW_BY_CAMERA, NORMALIZED_MISTAKE_REMARK

MISTAKE_FIELDS = ("start", "end", "verb", "this", "that", "label", "remark")
ALLOWED_LABELS = {"correct", "mistake", "correction"}
ERROR_ORDER = (
    "wrong order",
    "wrong position",
    "shouldn't have happened",
    "previous one is mistake",
)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_error_type(raw: str) -> str:
    value = raw.strip().lower()
    try:
        return NORMALIZED_MISTAKE_REMARK[value]
    except KeyError as error:
        raise ValueError(f"unknown mistake remark: {raw!r}") from error


def load_mistake_csv(path: Path, *, allow_non_positive: bool = False) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row_number, values in enumerate(csv.reader(source), 1):
            if len(values) == 6:
                values.append("")
            if len(values) != 7:
                raise ValueError(f"{path}:{row_number}: expected 6 or 7 columns")
            raw = dict(zip(MISTAKE_FIELDS, values))
            start, end = int(raw["start"]), int(raw["end"])
            label = raw["label"].strip().lower()
            if label not in ALLOWED_LABELS:
                raise ValueError(f"{path}:{row_number}: unknown label {label!r}")
            if start >= end and not allow_non_positive:
                raise ValueError(f"{path}:{row_number}: non-positive interval [{start},{end})")
            error_type = normalize_error_type(raw["remark"]) if label == "mistake" else None
            if label != "mistake" and raw["remark"].strip():
                raise ValueError(f"{path}:{row_number}: non-mistake row has a remark")
            rows.append(
                {
                    "source_row": row_number,
                    "start_frame_30": start,
                    "end_frame_30_exclusive": end,
                    "verb": raw["verb"].strip(),
                    "this_object": raw["this"].strip(),
                    "that_object": raw["that"].strip(),
                    "label": label,
                    "remark_raw": raw["remark"].strip(),
                    "error_type": error_type,
                }
            )
    if not rows:
        raise ValueError(f"empty mistake CSV: {path}")
    return rows


def load_coarse_assembly_labels(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="", encoding="utf-8-sig") as source:
        for row_number, values in enumerate(csv.reader(source, delimiter="\t"), 1):
            if not values or not any(value.strip() for value in values):
                continue
            if len(values) < 3:
                raise ValueError(f"{path}:{row_number}: expected at least 3 tab fields")
            start, end = int(values[0]), int(values[1])
            label = values[2].strip()
            if start >= end:
                raise ValueError(f"{path}:{row_number}: non-positive interval [{start},{end})")
            if not label:
                raise ValueError(f"{path}:{row_number}: empty coarse action label")
            rows.append(
                {
                    "source_row": row_number,
                    "start_frame_30": start,
                    "end_frame_30_exclusive": end,
                    "action_label": label,
                }
            )
    if not rows:
        raise ValueError(f"empty coarse assembly labels: {path}")
    return rows


def assembly_crop_bounds(
    coarse_rows: list[dict[str, Any]], mistake_rows: list[dict[str, Any]]
) -> tuple[int, int]:
    if not coarse_rows or not mistake_rows:
        raise ValueError("assembly crop requires coarse and mistake annotations")
    start = min(
        min(int(row["start_frame_30"]) for row in coarse_rows),
        min(int(row["start_frame_30"]) for row in mistake_rows),
    )
    end = max(
        max(int(row["end_frame_30_exclusive"]) for row in coarse_rows),
        max(int(row["end_frame_30_exclusive"]) for row in mistake_rows),
    )
    if start >= end:
        raise ValueError(f"non-positive assembly crop [{start},{end})")
    return start, end


def load_view_inventory(path: Path) -> dict[str, set[str]]:
    result: dict[str, set[str]] = defaultdict(set)
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line.startswith("assembly_") or "/" not in line:
            continue
        sequence, view = line[len("assembly_") :].rsplit("/", 1)
        result[sequence].add(view)
    return dict(result)


def minimum_ego_view(views: set[str]) -> tuple[int, str] | None:
    eligible = sorted((index, camera) for camera, index in EGO_VIEW_BY_CAMERA.items() if camera in views)
    return eligible[0] if eligible else None


def load_fine_annotations(root: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    split_by_video: dict[str, str] = {}
    for split in ("train", "validation", "test"):
        path = root / f"{split}.csv"
        with path.open(newline="", encoding="utf-8-sig") as source:
            for raw in csv.DictReader(source):
                start = int(raw["start_frame"])
                end = int(raw["end_frame"])
                if start > end:
                    raise ValueError(f"{path}: invalid inclusive interval [{start},{end}]")
                video = raw["video"]
                prior = split_by_video.setdefault(video, split)
                if prior != split:
                    raise ValueError(f"fine video occurs in multiple splits: {video}")
                by_video[video].append(
                    {
                        "annotation_id": int(raw["id"]),
                        "start_frame_30": start,
                        "end_frame_30_inclusive": end,
                        "action_id": int(raw["action_id"]),
                        "verb_id": int(raw["verb_id"]),
                        "noun_id": int(raw["noun_id"]),
                        "action_label": raw["action_cls"].strip(),
                        "verb_label": raw["verb_cls"].strip(),
                        "noun_label": raw["noun_cls"].strip(),
                        "toy_id": raw["toy_id"].strip(),
                        "toy_name": raw["toy_name"].strip(),
                        "is_shared": bool(int(raw["is_shared"])),
                        "is_rgb": bool(int(raw["is_RGB"])),
                    }
                )
    for rows in by_video.values():
        rows.sort(
            key=lambda row: (
                row["start_frame_30"],
                row["end_frame_30_inclusive"],
                row["annotation_id"],
            )
        )
    return dict(by_video), split_by_video


def clip_fine_segments(
    rows: list[dict[str, Any]], crop_start_30: int, crop_end_30: int
) -> list[dict[str, Any]]:
    crop_start_60, crop_end_60 = 2 * crop_start_30, 2 * crop_end_30
    clipped: list[dict[str, Any]] = []
    for raw in rows:
        start_60 = 2 * int(raw["start_frame_30"])
        end_60 = 2 * (int(raw["end_frame_30_inclusive"]) + 1)
        left, right = max(start_60, crop_start_60), min(end_60, crop_end_60)
        if left >= right:
            continue
        item = dict(raw)
        item["output_start_frame_60"] = left - crop_start_60
        item["output_end_frame_60_exclusive"] = right - crop_start_60
        clipped.append(item)
    return clipped


def map_mistake_segments(
    rows: list[dict[str, Any]], crop_start_30: int, crop_end_30: int
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for raw in rows:
        start, end = int(raw["start_frame_30"]), int(raw["end_frame_30_exclusive"])
        if not (crop_start_30 <= start < end <= crop_end_30):
            raise ValueError("mistake interval lies outside assembly crop")
        item = dict(raw)
        item["output_start_frame_60"] = 2 * (start - crop_start_30)
        item["output_end_frame_60_exclusive"] = 2 * (end - crop_start_30)
        mapped.append(item)
    return mapped


def map_coarse_segments(
    rows: list[dict[str, Any]], crop_start_30: int, crop_end_30: int
) -> list[dict[str, Any]]:
    mapped: list[dict[str, Any]] = []
    for raw in rows:
        start, end = int(raw["start_frame_30"]), int(raw["end_frame_30_exclusive"])
        if not (crop_start_30 <= start < end <= crop_end_30):
            raise ValueError("coarse interval lies outside assembly crop")
        item = dict(raw)
        item["output_start_frame_60"] = 2 * (start - crop_start_30)
        item["output_end_frame_60_exclusive"] = 2 * (end - crop_start_30)
        mapped.append(item)
    return mapped


def build_state_runs(
    fine_segments: list[dict[str, Any]],
    mistake_segments: list[dict[str, Any]],
    total_frames: int,
) -> list[dict[str, Any]]:
    boundaries = {0, total_frames}
    for segment in fine_segments + mistake_segments:
        boundaries.add(int(segment["output_start_frame_60"]))
        boundaries.add(int(segment["output_end_frame_60_exclusive"]))
    ordered_boundaries = sorted(boundaries)
    runs: list[dict[str, Any]] = []
    error_rank = {value: index for index, value in enumerate(ERROR_ORDER)}
    for start, end in zip(ordered_boundaries, ordered_boundaries[1:]):
        active_fine = [
            segment
            for segment in fine_segments
            if int(segment["output_start_frame_60"]) <= start
            < int(segment["output_end_frame_60_exclusive"])
        ]
        active_source = [
            segment
            for segment in mistake_segments
            if int(segment["output_start_frame_60"]) <= start
            < int(segment["output_end_frame_60_exclusive"])
        ]
        labels: list[str] = []
        for segment in active_fine:
            label = str(segment["action_label"])
            if label not in labels:
                labels.append(label)
        errors = sorted(
            {
                str(segment["error_type"])
                for segment in active_source
                if segment["label"] == "mistake"
            },
            key=lambda value: (error_rank.get(value, len(error_rank)), value),
        )
        status = "mistake" if errors else ("ok" if labels else "none")
        runs.append(
            {
                "start_frame": start,
                "end_frame_exclusive": end,
                "action_labels": labels,
                "active_fine_annotation_ids": [
                    int(
                        segment["annotation_id"]
                        if "annotation_id" in segment
                        else segment["segment_index"]
                    )
                    for segment in active_fine
                ],
                "status": status,
                "error_types": errors,
                "active_mistake_source_rows": [
                    int(segment["source_row"])
                    for segment in active_source
                    if segment["label"] == "mistake"
                ],
            }
        )
    if not runs or runs[0]["start_frame"] != 0 or runs[-1]["end_frame_exclusive"] != total_frames:
        raise ValueError("state runs do not cover the complete crop")
    if any(left["end_frame_exclusive"] != right["start_frame"] for left, right in zip(runs, runs[1:])):
        raise ValueError("state runs are not contiguous")
    return runs
