"""Validation for Task_320's strict local-quality Raw population v3.1."""

from __future__ import annotations

import re
from typing import Any

from .config import MAX_DURATION_SECONDS, MIN_OUTPUT_FPS, SCOPES, SOURCE_REVISION
from .timeline import POLICIES, normalize_dataset

DIGEST = re.compile(r"^[0-9a-f]{64}$")
QUALITY_CONTRACT = "strict-local-quality-segmentation-v3.1"
STRICT_THRESHOLDS = {
    "qpos_velocity_rms_max": 0.04,
    "qpos_acceleration_rms_max": 0.05,
    "qpos_jerk_rms_max": 0.075,
    "robot_center_step_max": 0.04,
    "center_tracking_step_max": 0.035,
    "robot_center_acceleration_max": 0.045,
    "center_tracking_acceleration_max": 0.05,
    "robot_area_step_max": 0.015,
    "robot_contour_fscore_min": 0.65,
}


class RawContractError(ValueError):
    """A Raw v3.1 metadata record differs from the frozen contract."""


def _mapping(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise RawContractError(f"{field} must be an object")
    return value


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RawContractError(f"{field} must be a non-empty string")
    return value


def _number(value: Any, field: str) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise RawContractError(f"{field} must be numeric")
    return float(value)


def _frame_number(value: Any) -> int:
    match = re.search(r"(\d+)$", str(value))
    if match is None:
        raise RawContractError(f"frame ID has no terminal integer: {value}")
    return int(match.group(1))


def validate_quality_record(value: Any) -> dict[str, Any]:
    """Validate one metadata-last `accepted/v3.1/core/**/metadata.json`."""
    record = _mapping(value, "metadata")
    if record.get("schema_version") != "task320-raw-clip-v31-1.0":
        raise RawContractError("metadata.schema_version differs")
    if record.get("task") != "Task_320":
        raise RawContractError("metadata.task differs")
    if record.get("source_revision") != SOURCE_REVISION:
        raise RawContractError("metadata.source_revision differs")
    scope = record.get("replacement_scope")
    if scope not in SCOPES:
        raise RawContractError("metadata.replacement_scope is invalid")
    for field in (
        "sample_id",
        "source_path",
        "source_sha256",
        "source_mirror_key",
        "source_mirror_version_id",
        "source_dataset",
        "target_name",
    ):
        _string(record.get(field), f"metadata.{field}")
    if DIGEST.fullmatch(record["source_sha256"]) is None:
        raise RawContractError("metadata.source_sha256 is invalid")
    try:
        dataset = normalize_dataset(record["source_dataset"])
    except ValueError as error:
        raise RawContractError(str(error)) from error
    policy = POLICIES[dataset]

    timeline = _mapping(record.get("timeline"), "metadata.timeline")
    if (
        timeline.get("fps") != policy.output_fps
        or timeline.get("source_tick_hz") != policy.source_tick_hz
    ):
        raise RawContractError("timeline clock policy differs")
    for field in (
        "gap_compression_used",
        "looping_used",
        "duplicate_padding_used",
        "interpolation_used",
    ):
        if timeline.get(field) is not False:
            raise RawContractError(f"timeline.{field} must be false")
    source_ticks = timeline.get("source_ticks")
    role_rows = timeline.get("role_frame_ids")
    frame_count = timeline.get("frame_count")
    if (
        isinstance(frame_count, bool)
        or not isinstance(frame_count, int)
        or frame_count < 1
        or not isinstance(source_ticks, list)
        or len(source_ticks) != frame_count
        or not isinstance(role_rows, list)
        or len(role_rows) != frame_count
    ):
        raise RawContractError("timeline frame arrays are invalid")
    if any(
        isinstance(tick, bool) or not isinstance(tick, int) for tick in source_ticks
    ):
        raise RawContractError("timeline source ticks are invalid")
    if any(
        not policy.transition_is_contiguous(left, right)
        for left, right in zip(source_ticks, source_ticks[1:])
    ):
        raise RawContractError("timeline contains a real source gap")
    for position, row in enumerate(role_rows):
        row = _mapping(row, f"timeline.role_frame_ids[{position}]")
        if set(row) != {"originals", "pseudo_gt"}:
            raise RawContractError("timeline media role mapping is incomplete")
        original = _frame_number(row["originals"])
        pseudo = _frame_number(row["pseudo_gt"])
        tick = source_ticks[position]
        if dataset == "EgoDex":
            if original != tick or pseudo * 2 != tick:
                raise RawContractError("EgoDex media role mapping differs")
        elif original != tick or pseudo != tick:
            raise RawContractError("media role mapping differs")

    for name in ("input_video", "target_video"):
        probe = _mapping(record.get(name), f"metadata.{name}")
        if DIGEST.fullmatch(str(probe.get("sha256", ""))) is None:
            raise RawContractError(f"{name} SHA-256 is invalid")
        if (
            isinstance(probe.get("bytes"), bool)
            or not isinstance(probe.get("bytes"), int)
            or probe["bytes"] < 1
        ):
            raise RawContractError(f"{name} byte count is invalid")
    input_probe = record["input_video"]
    target_probe = record["target_video"]
    for field in ("width", "height", "fps", "frame_count"):
        if input_probe.get(field) != target_probe.get(field):
            raise RawContractError(f"Input/Target {field} differs")
    fps = input_probe.get("fps")
    if (
        not isinstance(fps, (int, float))
        or isinstance(fps, bool)
        or fps < MIN_OUTPUT_FPS
    ):
        raise RawContractError("encoded FPS is too low")
    if (
        abs(float(fps) - policy.output_fps) > 1e-6
        or input_probe.get("frame_count") != frame_count
    ):
        raise RawContractError("encoded media differs from source timeline")
    duration = frame_count / float(fps)
    if not 0 < duration <= MAX_DURATION_SECONDS:
        raise RawContractError(f"duration is outside (0, 10] seconds: {duration}")
    if timeline.get("shorter_than_one_second") is not (duration < 1.0):
        raise RawContractError("short-duration label differs")
    quality = _mapping(record.get("quality"), "metadata.quality")
    if quality.get("frame_count") != frame_count:
        raise RawContractError("quality frame count differs")
    if quality.get("human_mask_nonempty_count") != frame_count:
        raise RawContractError("quality contains an empty human mask")
    if quality.get("robot_mask_nonempty_count") != frame_count:
        raise RawContractError("quality contains an empty robot mask")
    if _number(quality.get("worst_removal_pct"), "quality.worst_removal_pct") < 95.0:
        raise RawContractError("residual-human removal threshold failed")
    if _number(
        quality.get("worst_human_changed_pct"),
        "quality.worst_human_changed_pct",
    ) < 90.0:
        raise RawContractError("human-region change threshold failed")
    if _number(
        quality.get("worst_unchanged_uncovered_human_pct"),
        "quality.worst_unchanged_uncovered_human_pct",
    ) > 10.0:
        raise RawContractError("uncovered human threshold failed")
    if quality.get("border_fail_count") != 0:
        raise RawContractError("Hand-Arm border coverage failed")
    if scope == "hand-arm" and _number(
        quality.get("worst_preserved_skin_boundary_pct"),
        "quality.worst_preserved_skin_boundary_pct",
    ) > 20.0:
        raise RawContractError("Hand-Arm boundary residual threshold failed")
    if quality.get("thresholds") != STRICT_THRESHOLDS:
        raise RawContractError("strict motion thresholds differ")
    for field, limit in STRICT_THRESHOLDS.items():
        observed = quality.get(field)
        if observed is None:
            continue
        if not isinstance(observed, (int, float)) or isinstance(observed, bool):
            raise RawContractError(f"quality.{field} is invalid")
        if field.endswith("_min"):
            if float(observed) < limit:
                raise RawContractError(f"quality.{field} failed")
        elif float(observed) > limit:
            raise RawContractError(f"quality.{field} failed")
    contract = _mapping(record.get("quality_contract"), "metadata.quality_contract")
    if contract.get("name") != QUALITY_CONTRACT:
        raise RawContractError("quality contract differs")
    for field in (
        "local_cutting",
        "strict_residual_human_gate",
        "hand_only_and_hand_arm_scopes_distinct",
        "strict_velocity_acceleration_jerk_limits",
        "strict_robot_mask_center_area_contour_limits",
        "worst_transition_rejection",
    ):
        if contract.get(field) is not True:
            raise RawContractError(f"quality_contract.{field} must be true")
    for field in ("whole_source_rejection", "pixel_interpolation", "qpos_smoothing"):
        if contract.get(field) is not False:
            raise RawContractError(f"quality_contract.{field} must be false")
    expected_population_status = (
        "selected-global-short-quota"
        if duration < 1.0
        else "always-selected-long"
    )
    if record.get("population_status") != expected_population_status:
        raise RawContractError("population status differs")
    return record


def canonical_source_order(
    record: dict[str, Any], embodiment_id: str
) -> tuple[Any, ...]:
    """Return stable source order for a selected v3.1 population."""
    valid = validate_quality_record(record)
    timeline = valid["timeline"]
    return (
        SCOPES.index(valid["replacement_scope"]),
        embodiment_id,
        valid["source_dataset"],
        valid["source_path"],
        timeline["first_source_tick"],
        timeline["last_source_tick"],
    )
