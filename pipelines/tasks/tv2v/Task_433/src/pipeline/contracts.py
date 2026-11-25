"""Gate A candidate and eventual four-file contract for Task 433."""

from __future__ import annotations

import re
from typing import Any

from .config import SOURCE_FPS, TASK_ID, TASK_NAME, WINDOW_FRAMES
from .render_contract import render_contract_sha256


REQUIRED_SAMPLE_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
SAMPLE_ID_RE = re.compile(rf"^{re.escape(TASK_ID)}_{re.escape(TASK_NAME)}_(\d{{9}})$")
SEQUENCE_RE = re.compile(r"^SNGS-(\d{3})$")
DIGEST_RE = re.compile(r"[0-9a-f]{64}")
CANDIDATE_KEYS = frozenset(
    {
        "sample_id",
        "ordinal",
        "logical_source_id",
        "split",
        "sequence",
        "sequence_number",
        "window_index",
        "start_frame_index",
        "end_frame_index_exclusive",
        "frame_count",
        "source_fps",
        "first_frame",
        "last_frame",
        "frame_member_inventory_sha256",
        "label_path",
        "label_sha256",
        "person_annotation_rows",
        "canonical_display_track_count",
        "canonical_visible_state_sha256",
        "display_identity_authority",
        "render_contract_sha256",
        "target_authority",
    }
)


def _exact_nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Task 433 {field} must be a non-negative integer")
    return value


def _expected_frame_path(split: str, sequence: str, frame_index: int) -> set[str]:
    basename = f"{frame_index + 1:06d}.jpg"
    prefix = f"{split}/{sequence}/"
    return {prefix + basename, prefix + "img1/" + basename}


def validate_candidate(candidate: dict[str, Any]) -> None:
    """Reject a manifest row that cannot bind the Task 433 temporal contract."""

    if not isinstance(candidate, dict) or set(candidate) != CANDIDATE_KEYS:
        missing = sorted(CANDIDATE_KEYS - set(candidate)) if isinstance(candidate, dict) else []
        extra = sorted(set(candidate) - CANDIDATE_KEYS) if isinstance(candidate, dict) else []
        raise ValueError(
            f"Task 433 candidate schema is not exact; missing={missing}, extra={extra}"
        )
    for field in (
        "sample_id",
        "logical_source_id",
        "split",
        "sequence",
        "first_frame",
        "last_frame",
        "label_path",
        "display_identity_authority",
        "target_authority",
    ):
        if not isinstance(candidate[field], str):
            raise ValueError(f"Task 433 {field} must be a string")
    ordinal = _exact_nonnegative_int(candidate["ordinal"], "ordinal")
    sequence_number = _exact_nonnegative_int(
        candidate["sequence_number"], "sequence_number"
    )
    window_index = _exact_nonnegative_int(candidate["window_index"], "window_index")
    start = _exact_nonnegative_int(candidate["start_frame_index"], "start_frame_index")
    end = _exact_nonnegative_int(
        candidate["end_frame_index_exclusive"], "end_frame_index_exclusive"
    )
    _exact_nonnegative_int(candidate["person_annotation_rows"], "person_annotation_rows")
    frame_count = _exact_nonnegative_int(candidate["frame_count"], "frame_count")
    source_fps = _exact_nonnegative_int(candidate["source_fps"], "source_fps")
    if candidate["split"] not in {"train", "valid", "test"}:
        raise ValueError("Task 433 candidate split is invalid")
    sequence_match = (
        SEQUENCE_RE.fullmatch(candidate["sequence"])
        if isinstance(candidate["sequence"], str)
        else None
    )
    if (
        sequence_match is None
        or int(sequence_match.group(1)) == 0
        or int(sequence_match.group(1)) != sequence_number
    ):
        raise ValueError("Task 433 sequence and sequence_number are inconsistent")
    if frame_count != WINDOW_FRAMES:
        raise ValueError("Task 433 candidate must contain exactly 150 frames")
    if source_fps != SOURCE_FPS:
        raise ValueError("Task 433 candidate must use the official 25-fps timeline")
    if end - start != WINDOW_FRAMES:
        raise ValueError("Task 433 frame interval is inconsistent")
    if (
        end > 750
        or window_index != start // WINDOW_FRAMES
    ):
        raise ValueError("Task 433 window is outside the 750-frame source timeline")
    expected_logical_id = (
        f"{candidate['split']}:{candidate['sequence']}:"
        f"frames-{start:06d}-{end - 1:06d}"
    )
    if candidate["logical_source_id"] != expected_logical_id:
        raise ValueError("Task 433 logical_source_id is not reconstructed from the window")
    expected_label_path = (
        f"{candidate['split']}/{candidate['sequence']}/Labels-GameState.json"
    )
    if candidate["label_path"] != expected_label_path:
        raise ValueError("Task 433 label_path is not the exact sequence label member")
    if candidate["first_frame"] not in _expected_frame_path(
        candidate["split"], candidate["sequence"], start
    ) or candidate["last_frame"] not in _expected_frame_path(
        candidate["split"], candidate["sequence"], end - 1
    ):
        raise ValueError("Task 433 source frame paths do not match the frozen interval")
    if candidate["target_authority"] != "official-v1.3-bbox_pitch-bottom-middle":
        raise ValueError("Task 433 target authority is not official GSR v1.3 bbox_pitch")
    match = SAMPLE_ID_RE.fullmatch(str(candidate["sample_id"]))
    if match is None or int(match.group(1)) != ordinal:
        raise ValueError("Task 433 sample_id is not canonical for its ordinal")
    if candidate["display_identity_authority"] != (
        "observable-first-appearance-v1;raw-track-id-forbidden"
    ):
        raise ValueError("Task 433 display identity is not observable-first-appearance-v1")
    display_count = candidate["canonical_display_track_count"]
    if (
        not isinstance(display_count, int)
        or isinstance(display_count, bool)
        or not 0 <= display_count <= 99
    ):
        raise ValueError("Task 433 canonical display-track count is invalid")
    if display_count > candidate["person_annotation_rows"]:
        raise ValueError("Task 433 display-track count exceeds person annotation rows")
    for field in (
        "frame_member_inventory_sha256",
        "label_sha256",
        "canonical_visible_state_sha256",
        "render_contract_sha256",
    ):
        digest = candidate[field]
        if not isinstance(digest, str) or DIGEST_RE.fullmatch(digest) is None:
            raise ValueError(f"Task 433 {field} is not a lowercase SHA-256")
    if candidate["render_contract_sha256"] != render_contract_sha256():
        raise ValueError("Task 433 render contract digest does not match the frozen implementation")
