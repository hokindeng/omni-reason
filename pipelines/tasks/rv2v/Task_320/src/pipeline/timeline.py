"""Verified, source-aware HandEdit timeline reconstruction."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import re
from typing import Iterable, Mapping, Sequence


ROLE_NAMES = ("originals", "pseudo_gt", "hand_masks", "robot_masks")


class TimelineError(ValueError):
    """A shard cannot be mapped to a verified, gap-preserving timeline."""


@dataclass(frozen=True)
class TimelinePolicy:
    dataset: str
    source_tick_hz: int
    output_fps: int
    expected_tick_delta: int
    tick_delta_tolerance: int
    provenance: str

    def transition_is_contiguous(self, left_tick: int, right_tick: int) -> bool:
        delta = right_tick - left_tick
        return delta > 0 and abs(delta - self.expected_tick_delta) <= self.tick_delta_tolerance


@dataclass(frozen=True)
class TimelineFrame:
    exported_frame_id: str
    source_tick: int
    timestamp_seconds: float
    qpos_row: int
    role_frame_ids: Mapping[str, str]


@dataclass(frozen=True)
class Timeline:
    policy: TimelinePolicy
    frames: tuple[TimelineFrame, ...]
    transition_contiguous: tuple[bool, ...]

    def __post_init__(self) -> None:
        if len(self.transition_contiguous) != len(self.frames):
            raise TimelineError("transition flags must match frame count")
        if self.frames and self.transition_contiguous[0]:
            raise TimelineError("the first frame cannot have an incoming transition")


POLICIES = {
    "ARCTIC": TimelinePolicy("ARCTIC", 30, 30, 1, 0, "ARCTIC synchronized RGB frames at 30 FPS"),
    "HOI4D": TimelinePolicy("HOI4D", 15, 15, 1, 0, "HOI4D RGB frames at 15 FPS"),
    "HO-Cap": TimelinePolicy("HO-Cap", 30, 30, 1, 0, "HO-Cap exported color-frame indices; official toolkit video writers use 30 FPS"),
    "OakInk2": TimelinePolicy("OakInk2", 120, 30, 4, 1, "OakInk2 official FPS_MOCAP=120 and FPS_VIDEO=30; image frame IDs are mocap-clock IDs"),
    "EgoDex": TimelinePolicy("EgoDex", 30, 15, 2, 0, "EgoDex source is 30 Hz; pinned HandEdit exports every second source frame"),
}
ALIASES = {"arctic": "ARCTIC", "hoi4d": "HOI4D", "ho-cap": "HO-Cap", "hocap": "HO-Cap", "oakink2": "OakInk2", "egodex": "EgoDex"}


def normalize_dataset(value: object) -> str:
    text = str(value or "").strip()
    normalized = ALIASES.get(text.lower())
    if normalized is None:
        raise TimelineError(f"unsupported or unresolved source dataset: {text!r}")
    return normalized


def load_test_split_dataset_map(path: Path) -> dict[str, str]:
    resolved: dict[str, str] = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"source_dataset", "test_path"}.issubset(reader.fieldnames or []):
            raise TimelineError("split manifest lacks source_dataset/test_path")
        for row in reader:
            test_path = str(row["test_path"]).strip()
            dataset = normalize_dataset(row["source_dataset"])
            previous = resolved.setdefault(test_path, dataset)
            if previous != dataset:
                raise TimelineError(f"conflicting split mapping for {test_path}")
    if not resolved:
        raise TimelineError("split manifest is empty")
    return resolved


def resolve_dataset(declared: object, source_path: str, test_split_dataset_map: Mapping[str, str] | None = None) -> str:
    if declared is not None and str(declared).strip():
        return normalize_dataset(declared)
    if test_split_dataset_map is None or source_path not in test_split_dataset_map:
        raise TimelineError(f"source dataset is unresolved for {source_path}")
    return normalize_dataset(test_split_dataset_map[source_path])


def frame_number(frame_id: str) -> int:
    match = re.search(r"(\d+)$", str(frame_id))
    if match is None:
        raise TimelineError(f"frame ID has no numeric suffix: {frame_id}")
    return int(match.group(1))


def _number_index(frame_ids: Iterable[str], role: str) -> dict[int, str]:
    index: dict[int, str] = {}
    for frame_id in frame_ids:
        number = frame_number(frame_id)
        if number in index:
            raise TimelineError(f"duplicate numeric {role} frame ID: {number}")
        index[number] = str(frame_id)
    return index


def _qpos_rows(exported_numbers: Sequence[int], source_ticks: Sequence[int], *, dataset: str, qpos_row_count: int, qpos_frame_ids: Sequence[int] | None) -> list[int]:
    if qpos_row_count < 1:
        raise TimelineError("qpos array is empty")
    if qpos_frame_ids is not None:
        if len(qpos_frame_ids) != qpos_row_count:
            raise TimelineError("qpos frame_ids length differs from qpos rows")
        row_by_id: dict[int, int] = {}
        for row, value in enumerate(qpos_frame_ids):
            number = int(value)
            if number in row_by_id:
                raise TimelineError(f"duplicate qpos frame ID: {number}")
            row_by_id[number] = row
        rows: list[int] = []
        for exported, tick in zip(exported_numbers, source_ticks):
            candidates = (exported, tick) if dataset == "EgoDex" else (tick,)
            match = next((row_by_id[value] for value in candidates if value in row_by_id), None)
            if match is None:
                raise TimelineError(f"qpos missing frame {exported} / source tick {tick}")
            rows.append(match)
        return rows
    if dataset == "EgoDex":
        if any(value < 0 or value >= qpos_row_count for value in exported_numbers):
            raise TimelineError("EgoDex exported frame ID is outside positional qpos rows")
        return list(exported_numbers)
    if qpos_row_count != len(exported_numbers):
        raise TimelineError("qpos has no frame_ids and cannot be positionally aligned")
    return list(range(qpos_row_count))


def build_timeline(dataset_value: object, role_frame_ids: Mapping[str, Iterable[str]], *, qpos_row_count: int, qpos_frame_ids: Sequence[int] | None = None) -> Timeline:
    dataset = normalize_dataset(dataset_value)
    policy = POLICIES[dataset]
    missing = set(ROLE_NAMES) - set(role_frame_ids)
    if missing:
        raise TimelineError(f"missing frame roles: {sorted(missing)}")
    by_role = {role: _number_index(role_frame_ids[role], role) for role in ROLE_NAMES}
    if dataset == "EgoDex":
        exported_numbers = sorted(set(by_role["pseudo_gt"]) & set(by_role["hand_masks"]) & set(by_role["robot_masks"]))
        exported_numbers = [value for value in exported_numbers if 2 * value in by_role["originals"]]
        source_ticks = [2 * value for value in exported_numbers]
    else:
        exported_numbers = sorted(set.intersection(*(set(by_role[role]) for role in ROLE_NAMES)))
        source_ticks = list(exported_numbers)
    if not exported_numbers:
        raise TimelineError("no fully aligned exported frames")
    qpos_rows = _qpos_rows(exported_numbers, source_ticks, dataset=dataset, qpos_row_count=qpos_row_count, qpos_frame_ids=qpos_frame_ids)
    frames: list[TimelineFrame] = []
    for exported, tick, qpos_row in zip(exported_numbers, source_ticks, qpos_rows):
        role_ids = {role: by_role[role][tick if dataset == "EgoDex" and role == "originals" else exported] for role in ROLE_NAMES}
        frames.append(TimelineFrame(by_role["pseudo_gt"][exported], tick, tick / policy.source_tick_hz, qpos_row, role_ids))
    contiguous = [False]
    contiguous.extend(policy.transition_is_contiguous(left.source_tick, right.source_tick) for left, right in zip(frames, frames[1:]))
    return Timeline(policy, tuple(frames), tuple(contiguous))


def build_media_timeline(
    dataset_value: object,
    role_frame_ids: Mapping[str, Iterable[str]],
) -> Timeline:
    """Build a source-clock timeline from aligned Input/Target image roles."""
    dataset = normalize_dataset(dataset_value)
    policy = POLICIES[dataset]
    required = ("originals", "pseudo_gt")
    missing = set(required) - set(role_frame_ids)
    if missing:
        raise TimelineError(f"missing media roles: {sorted(missing)}")
    by_role = {role: _number_index(role_frame_ids[role], role) for role in required}
    if dataset == "EgoDex":
        exported_numbers = sorted(
            value for value in by_role["pseudo_gt"] if 2 * value in by_role["originals"]
        )
        source_ticks = [2 * value for value in exported_numbers]
    else:
        exported_numbers = sorted(set(by_role["originals"]) & set(by_role["pseudo_gt"]))
        source_ticks = list(exported_numbers)
    if not exported_numbers:
        raise TimelineError("no aligned Input/Target media frames")
    frames = [
        TimelineFrame(
            by_role["pseudo_gt"][exported],
            tick,
            tick / policy.source_tick_hz,
            -1,
            {
                "originals": by_role["originals"][tick if dataset == "EgoDex" else exported],
                "pseudo_gt": by_role["pseudo_gt"][exported],
            },
        )
        for exported, tick in zip(exported_numbers, source_ticks)
    ]
    contiguous = [False]
    contiguous.extend(
        policy.transition_is_contiguous(left.source_tick, right.source_tick)
        for left, right in zip(frames, frames[1:])
    )
    return Timeline(policy, tuple(frames), tuple(contiguous))


def partition_media_timeline(
    timeline: Timeline, *, max_duration_seconds: float = 10.0
) -> tuple[tuple[TimelineFrame, ...], ...]:
    """Split real gaps and balance each run into clips no longer than the cap."""
    if not math.isfinite(max_duration_seconds) or max_duration_seconds <= 0:
        raise TimelineError("max duration must be finite and positive")
    max_frames = math.floor(timeline.policy.output_fps * max_duration_seconds)
    if max_frames < 1:
        raise TimelineError("max duration permits no frames")
    if not timeline.frames:
        return ()
    runs: list[tuple[TimelineFrame, ...]] = []
    start = 0
    for position in range(1, len(timeline.frames)):
        if not timeline.transition_contiguous[position]:
            runs.append(tuple(timeline.frames[start:position]))
            start = position
    runs.append(tuple(timeline.frames[start:]))
    segments: list[tuple[TimelineFrame, ...]] = []
    for run in runs:
        chunk_count = math.ceil(len(run) / max_frames)
        base, extra = divmod(len(run), chunk_count)
        offset = 0
        for chunk_index in range(chunk_count):
            length = base + (1 if chunk_index < extra else 0)
            segments.append(tuple(run[offset : offset + length]))
            offset += length
        if offset != len(run):
            raise TimelineError("media run partition lost frames")
    return tuple(segments)


def select_short_population(
    long_sample_ids: Iterable[str],
    short_sample_ids: Iterable[str],
    *,
    max_short_fraction: float = 0.25,
    salt: str = "task320-raw-v3-short-quota-1",
) -> tuple[str, ...]:
    """Select a deterministic short subset whose final share meets the cap."""
    if not 0 <= max_short_fraction < 1:
        raise TimelineError("short fraction must be in [0, 1)")
    long_ids = tuple(sorted(set(str(value) for value in long_sample_ids)))
    short_ids = tuple(sorted(set(str(value) for value in short_sample_ids)))
    if set(long_ids) & set(short_ids):
        raise TimelineError("long and short populations overlap")
    if max_short_fraction == 0:
        return ()
    limit = math.floor(len(long_ids) * max_short_fraction / (1 - max_short_fraction))
    ranked = sorted(
        short_ids,
        key=lambda value: hashlib.sha256(f"{salt}|{value}".encode()).digest(),
    )
    return tuple(sorted(ranked[:limit]))
