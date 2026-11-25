"""Fail-closed validation of Task 311's complete source-text screening report."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .composite_raw import EXPECTED_VIDEO_COUNT, canonical_bytes


SCREENING_SCHEMA = "task311-source-text-screening/1"
ELIGIBLE_DECISION = "ELIGIBLE_NO_DETECTED_TEXT"
EXCLUDED_DECISION = "EXCLUDE"
EXPECTED_DETECTOR_BINDING = {
    "name": "task311-rapidocr-source-text-screen",
    "version": "1.0.0",
    "rapidocr_version": "3.9.2",
    "onnxruntime_version": "1.29.0",
    "opencv_version": "4.14.0",
    "numpy_version": "2.4.2",
    "sampling_fps": 2.0,
    "detector_limit_side_len": 640,
    "detector_limit_type": "max",
    "recorded_score_min": 0.60,
    "strong_score_min": 0.75,
    "strong_min_alnum_characters": 2,
    "persistent_single_character_score_min": 0.90,
    "persistent_single_character_corner_band": 0.12,
    "persistent_single_character_max_box_edge": 0.20,
    "persistent_single_character_center_distance_max": 0.03,
    "persistent_single_character_min_frames": 3,
    "persistent_single_character_min_span_seconds": 1.0,
    "persistent_single_character_max_span_seconds": 5.0,
}
EXPECTED_MODEL_BINDING = {
    "PP-OCRv6_det_small.onnx": {
        "bytes": 9_929_594,
        "sha256": "090f04abcd9d9a7498bc4ebf677e4cb9bdce1fe4197ddb7e529f1ef44e1ff94f",
    },
    "PP-OCRv6_rec_small.onnx": {
        "bytes": 21_234_383,
        "sha256": "6f327246b50388f3c176ae304bd95767ea6dc0c9ae92153ef8cbe210b3c14884",
    },
    "ch_ppocr_mobile_v2.0_cls_mobile.onnx": {
        "bytes": 585_532,
        "sha256": "e47acedf663230f8863ff1ab0e64dd2d82b838fceb5957146dab185a89d6215c",
    },
}


@dataclass(frozen=True)
class SourceScreening:
    generation_commit: str
    raw_inventory_sha256: str
    screening_config_sha256: str
    screening_sha256: str
    records_by_video_id: dict[str, dict[str, Any]]

    @property
    def eligible_video_ids(self) -> frozenset[str]:
        return frozenset(
            video_id
            for video_id, record in self.records_by_video_id.items()
            if record["decision"] == ELIGIBLE_DECISION
        )

    @property
    def excluded_video_ids(self) -> frozenset[str]:
        return frozenset(self.records_by_video_id) - self.eligible_video_ids

    def record_for(self, video_id: str) -> dict[str, Any]:
        try:
            return self.records_by_video_id[video_id]
        except KeyError as error:
            raise ValueError(f"Source screening lacks video ID {video_id}") from error


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _is_git_commit(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 40
        and all(character in "0123456789abcdef" for character in value)
    )


def _safe_video_member(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    path = PurePosixPath(value)
    return (
        not path.is_absolute()
        and ".." not in path.parts
        and len(path.parts) == 3
        and path.parts[0] == "NExTVideo"
        and path.suffix == ".mp4"
    )


def load_source_screening(
    path: Path,
    *,
    raw_inventory: dict[str, Any] | None = None,
) -> SourceScreening:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != SCREENING_SCHEMA
        or value.get("status") != "PASS"
        or value.get("video_count") != EXPECTED_VIDEO_COUNT
    ):
        raise ValueError("Task 311 source screening is not complete PASS")
    screening_sha256 = value.get("screening_sha256")
    unsigned = {key: item for key, item in value.items() if key != "screening_sha256"}
    if (
        not _is_sha256(screening_sha256)
        or hashlib.sha256(canonical_bytes(unsigned)).hexdigest() != screening_sha256
    ):
        raise ValueError("Task 311 source-screening digest differs")
    config = value.get("screening_config")
    config_sha256 = value.get("screening_config_sha256")
    if (
        not isinstance(config, dict)
        or config.get("schema") != "task311-source-text-screening-config/1"
        or not _is_sha256(config_sha256)
        or hashlib.sha256(canonical_bytes(config)).hexdigest() != config_sha256
    ):
        raise ValueError("Task 311 source-screening config binding differs")
    detector = config.get("detector")
    if (
        not isinstance(detector, dict)
        or any(
            detector.get(key) != expected
            for key, expected in EXPECTED_DETECTOR_BINDING.items()
        )
        or detector.get("models") != EXPECTED_MODEL_BINDING
    ):
        raise ValueError("Task 311 source-screening detector policy differs")
    raw_inventory_sha256 = value.get("raw_inventory_sha256")
    if (
        not _is_sha256(raw_inventory_sha256)
        or config.get("raw_inventory_sha256") != raw_inventory_sha256
    ):
        raise ValueError("Task 311 source screening lacks one Raw inventory binding")
    if raw_inventory is not None and (
        raw_inventory.get("inventory_sha256") != raw_inventory_sha256
    ):
        raise ValueError("Source screening and supplied Raw inventory differ")

    records = value.get("records")
    if not isinstance(records, list) or len(records) != EXPECTED_VIDEO_COUNT:
        raise ValueError("Task 311 source-screening record census differs")
    if any(not isinstance(record, dict) for record in records):
        raise ValueError("Malformed Task 311 source-screening record")
    logical_members = [record.get("logical_member") for record in records]
    if logical_members != sorted(logical_members):
        raise ValueError("Task 311 source-screening records are not canonically ordered")
    raw_by_member = (
        {record["logical_member"]: record for record in raw_inventory["videos"]}
        if raw_inventory is not None
        else {}
    )
    by_video: dict[str, dict[str, Any]] = {}
    for record in records:
        member = record.get("logical_member")
        video_id = record.get("video_id")
        decision = record.get("decision")
        reasons = record.get("reason_codes")
        if (
            not _safe_video_member(member)
            or not isinstance(video_id, str)
            or not video_id.isdigit()
            or not _is_sha256(record.get("raw_sha256"))
            or decision not in {ELIGIBLE_DECISION, EXCLUDED_DECISION}
            or not isinstance(reasons, list)
            or any(not isinstance(reason, str) or not reason for reason in reasons)
            or (decision == ELIGIBLE_DECISION and reasons)
            or (decision == EXCLUDED_DECISION and not reasons)
        ):
            raise ValueError(f"Malformed source-screening decision for {member!r}")
        if video_id in by_video:
            raise ValueError(f"Duplicate source-screening video ID: {video_id}")
        raw_record = raw_by_member.get(member)
        if raw_inventory is not None and (
            raw_record is None
            or raw_record.get("sha256") != record["raw_sha256"]
            or raw_record.get("backend") != record.get("raw_backend")
        ):
            raise ValueError(f"Source-screening Raw identity differs: {member}")
        detections = record.get("detections", [])
        if not isinstance(detections, list) or any(
            not isinstance(detection, dict)
            or "text" in detection
            or not _is_sha256(detection.get("text_sha256"))
            for detection in detections
        ):
            raise ValueError(f"Malformed privacy-minimized OCR record: {member}")
        by_video[video_id] = record
    if len(by_video) != EXPECTED_VIDEO_COUNT:
        raise ValueError("Task 311 source-screening video IDs are incomplete")
    eligible_count = sum(
        record["decision"] == ELIGIBLE_DECISION for record in records
    )
    if (
        value.get("eligible_video_count") != eligible_count
        or value.get("excluded_video_count") != EXPECTED_VIDEO_COUNT - eligible_count
    ):
        raise ValueError("Task 311 source-screening decision counts differ")
    generation_commit = value.get("generation_commit")
    if (
        not _is_git_commit(generation_commit)
        or config.get("generation_commit") != generation_commit
    ):
        raise ValueError("Task 311 source-screening commit binding is malformed")
    return SourceScreening(
        generation_commit=generation_commit,
        raw_inventory_sha256=raw_inventory_sha256,
        screening_config_sha256=config_sha256,
        screening_sha256=screening_sha256,
        records_by_video_id=by_video,
    )
