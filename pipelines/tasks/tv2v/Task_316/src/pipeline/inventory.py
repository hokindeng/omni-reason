"""Deterministic Full eligibility and window construction for Task 316."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from numbers import Integral

from .config import (
    ALIGNMENT_POLICY,
    TASK_ID,
    TASK_NAME,
    WINDOW_POLICY,
    AlignmentPolicy,
    WindowPolicy,
)


INVENTORY_SCHEMA = "task316-gigahands-formal-inventory/3"


def canonical_digest(value) -> str:
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    ).hexdigest()


def _frames(values: Iterable[int]) -> tuple[int, ...]:
    result = []
    for value in values:
        if isinstance(value, bool) or not isinstance(value, Integral):
            raise ValueError("window frame indexes must be integers")
        frame = int(value)
        if frame < 0:
            raise ValueError("window frame indexes must be non-negative")
        result.append(frame)
    if not result or result != sorted(set(result)):
        raise ValueError("window frame indexes must be non-empty, unique, and sorted")
    return tuple(result)


def contiguous_windows(
    frame_indexes: Iterable[int],
    *,
    tracked_first: int,
    tracked_last: int,
    rgb_frame_count: int,
    policy: WindowPolicy = WINDOW_POLICY,
) -> tuple[tuple[int, int], ...]:
    """Return frozen non-overlapping windows inside every exact contiguous run."""

    frames = _frames(frame_indexes)
    if (
        isinstance(tracked_first, bool)
        or isinstance(tracked_last, bool)
        or isinstance(rgb_frame_count, bool)
        or not all(isinstance(value, Integral) for value in (tracked_first, tracked_last, rgb_frame_count))
        or tracked_first < 0
        or tracked_last < tracked_first
        or rgb_frame_count < 1
        or policy.length < 1
        or policy.stride != policy.length
        or not 1 <= policy.minimum_tail <= policy.length
    ):
        raise ValueError("invalid tracked/RGB bounds or Task 316 window policy")
    retained = [
        frame
        for frame in frames
        if int(tracked_first) <= frame <= int(tracked_last) and frame < int(rgb_frame_count)
    ]
    runs: list[list[int]] = []
    for frame in retained:
        if not runs or frame != runs[-1][-1] + 1:
            runs.append([frame])
        else:
            runs[-1].append(frame)
    windows = []
    for run in runs:
        offset = 0
        while len(run) - offset >= policy.length:
            start = run[offset]
            windows.append((start, start + policy.length))
            offset += policy.stride
        if len(run) - offset >= policy.minimum_tail:
            windows.append((run[offset], run[-1] + 1))
    return tuple(windows)


def mano_record_passes(record, policy: AlignmentPolicy = ALIGNMENT_POLICY) -> bool:
    if record.get("status") != "measured":
        return False
    return all(
        record.get(side, {}).get("median_error_mm", float("inf"))
        <= policy.mano_median_error_max_mm
        and record.get(side, {}).get("p95_error_mm", float("inf"))
        <= policy.mano_p95_error_max_mm
        for side in ("left", "right")
    )


def visual_side_passes(side_record, policy: AlignmentPolicy = ALIGNMENT_POLICY) -> bool:
    median = side_record.get("median_error_px")
    p95 = side_record.get("p95_error_px")
    return (
        side_record.get("matched_sample_frame_count", 0)
        >= policy.visual_minimum_matched_frames
        and isinstance(median, (int, float))
        and not isinstance(median, bool)
        and isinstance(p95, (int, float))
        and not isinstance(p95, bool)
        and median <= policy.visual_median_error_max_px
        and p95 <= policy.visual_p95_error_max_px
    )


def visual_record_passes(record, policy: AlignmentPolicy = ALIGNMENT_POLICY) -> bool:
    if record.get("status") != "measured":
        return False
    alignment = record.get("visual_alignment", {})
    return any(
        visual_side_passes(alignment.get(side, {}), policy)
        for side in ("left", "right")
    )


def formal_sample_id(candidate_ordinal: int) -> str:
    """Return the opaque task-scoped ID for a frozen candidate ordinal.

    Dataset/session/object/camera/window identity belongs in ``source_id`` and
    Metadata, never in the published sample directory name.
    """

    if (
        isinstance(candidate_ordinal, bool)
        or not isinstance(candidate_ordinal, Integral)
        or not 0 <= int(candidate_ordinal) <= 999_999_999
    ):
        raise ValueError("candidate ordinal must be an integer in [0, 999999999]")
    return f"{TASK_ID}_{TASK_NAME}_{int(candidate_ordinal):09d}"


def validate_candidate_identity_order(candidates) -> None:
    """Fail closed unless candidate IDs exactly match their frozen list order."""

    if not isinstance(candidates, list):
        raise ValueError("formal inventory candidates must be a list")
    for expected_ordinal, candidate in enumerate(candidates):
        if not isinstance(candidate, dict):
            raise ValueError("formal inventory candidate must be an object")
        observed_ordinal = candidate.get("candidate_ordinal")
        if (
            isinstance(observed_ordinal, bool)
            or not isinstance(observed_ordinal, Integral)
            or int(observed_ordinal) != expected_ordinal
        ):
            raise ValueError("formal inventory candidate ordinals are not continuous")
        if candidate.get("sample_id") != formal_sample_id(expected_ordinal):
            raise ValueError("formal inventory sample ID differs from its ordinal")


def validate_selection_coverage(selection) -> None:
    """Fail closed unless coverage references the selection's opaque sample IDs.

    Content-derived source identities may appear in inventory provenance and
    Metadata, but never in fields that claim to contain selected sample IDs.
    """

    if not isinstance(selection, dict) or not isinstance(selection.get("samples"), list):
        raise ValueError("Gate B selection samples must be a list")
    expected: dict[str, list[str]] = {}
    sample_ids = []
    for sample in selection["samples"]:
        if not isinstance(sample, dict):
            raise ValueError("Gate B selection sample must be an object")
        sample_id = sample.get("sample_id")
        strata = sample.get("strata")
        if not isinstance(sample_id, str) or not isinstance(strata, list) or not strata:
            raise ValueError("Gate B selection sample identity/strata is invalid")
        if any(not isinstance(stratum, str) or not stratum for stratum in strata):
            raise ValueError("Gate B selection stratum is invalid")
        sample_ids.append(sample_id)
        for stratum in strata:
            expected.setdefault(stratum, []).append(sample_id)
    if not sample_ids or len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Gate B selection contains invalid sample IDs")
    if selection.get("coverage") != expected:
        raise ValueError("Gate B coverage must reference the selected opaque sample IDs")
