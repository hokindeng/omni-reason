"""Frozen Task_617 identity, candidate, style, and render configuration."""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any


TASK_ID = "Task_617"
TASK_NAME = "prompt_conditioned_analog_clock_time_shift"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.0.0"
SOURCE_DATASET = f"{TASK_NAME}_procedural"
SOURCE_SPLIT = "generated"
PILLOW_VERSION = "12.3.0"

SECONDS_PER_CYCLE = 12 * 60 * 60
START_TIME_STEP_SECONDS = 30
EXPECTED_FULL_SAMPLES = SECONDS_PER_CYCLE // START_TIME_STEP_SECONDS
SHIFT_MINUTES = (15, 30, 60, 120, -15, -30, -60, -120)

FORMAL_WIDTH = 320
FORMAL_HEIGHT = 320
FORMAL_FPS = 12
FORMAL_FRAMES = 72
PREVIEW_WIDTH = 192
PREVIEW_HEIGHT = 192
PREVIEW_FPS = 12
PREVIEW_FRAMES = 24
SUPERSAMPLE = 2

# One sample per shift, spread across the 12-hour cycle, including both wrap
# boundaries and every face style.
GATE_B_REVIEW_INDICES = (0, 177, 354, 539, 716, 893, 1070, 1439)


@dataclass(frozen=True)
class ClockStyle:
    key: str
    background_rgb: tuple[int, int, int]
    face_rgb: tuple[int, int, int]
    rim_rgb: tuple[int, int, int]
    tick_rgb: tuple[int, int, int]
    hour_hand_rgb: tuple[int, int, int]
    minute_hand_rgb: tuple[int, int, int]
    second_hand_rgb: tuple[int, int, int]


@dataclass(frozen=True)
class Candidate:
    index: int
    start_time_seconds: int
    shift_minutes: int
    style: ClockStyle

    @property
    def target_time_seconds(self) -> int:
        return (self.start_time_seconds + self.shift_minutes * 60) % SECONDS_PER_CYCLE

    @property
    def direction(self) -> str:
        return "forward" if self.shift_minutes > 0 else "backward"


CLOCK_STYLES = (
    ClockStyle(
        "ivory-navy",
        (225, 232, 239),
        (255, 252, 241),
        (35, 50, 69),
        (45, 59, 78),
        (23, 34, 51),
        (24, 92, 132),
        (207, 52, 61),
    ),
    ClockStyle(
        "mint-charcoal",
        (214, 235, 228),
        (244, 252, 247),
        (40, 66, 60),
        (54, 76, 71),
        (30, 42, 40),
        (31, 112, 105),
        (218, 82, 50),
    ),
    ClockStyle(
        "sand-plum",
        (239, 226, 205),
        (255, 249, 235),
        (91, 57, 76),
        (96, 69, 62),
        (58, 42, 48),
        (106, 55, 112),
        (196, 57, 70),
    ),
    ClockStyle(
        "slate-gold",
        (42, 52, 68),
        (234, 238, 241),
        (220, 172, 66),
        (65, 74, 88),
        (35, 43, 56),
        (41, 96, 145),
        (193, 51, 58),
    ),
)


def canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha256_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def validate_candidate_index(index: int) -> None:
    if isinstance(index, bool) or not isinstance(index, int):
        raise ValueError("candidate index must be an integer")
    if not 0 <= index < EXPECTED_FULL_SAMPLES:
        raise ValueError(
            f"candidate index must be in [0, {EXPECTED_FULL_SAMPLES - 1}]"
        )


def candidate_mapping(index: int) -> Candidate:
    validate_candidate_index(index)
    block = index // len(SHIFT_MINUTES)
    return Candidate(
        index=index,
        start_time_seconds=index * START_TIME_STEP_SECONDS,
        shift_minutes=SHIFT_MINUTES[index % len(SHIFT_MINUTES)],
        style=CLOCK_STYLES[block % len(CLOCK_STYLES)],
    )


def time_label(seconds: int) -> str:
    normalized = seconds % SECONDS_PER_CYCLE
    hour = normalized // 3600
    minute = (normalized % 3600) // 60
    second = normalized % 60
    display_hour = 12 if hour == 0 else hour
    return f"{display_hour:02d}:{minute:02d}:{second:02d}"


def candidate_id(index: int) -> str:
    candidate = candidate_mapping(index)
    start = time_label(candidate.start_time_seconds).replace(":", "-")
    amount = abs(candidate.shift_minutes)
    return (
        f"start-{start}__{candidate.direction}-{amount:03d}m__"
        f"{candidate.style.key}"
    )


def sample_id(index: int) -> str:
    validate_candidate_index(index)
    return f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"


def prompt(candidate_or_index: Candidate | int) -> str:
    candidate = (
        candidate_or_index
        if isinstance(candidate_or_index, Candidate)
        else candidate_mapping(candidate_or_index)
    )
    return (
        f"Shift this analog clock {candidate.direction} by "
        f"{abs(candidate.shift_minutes)} minutes. Keep the clock face, colors, "
        "frame timing, and ticking speed unchanged."
    )


def render_profile(name: str) -> OrderedDict[str, Any]:
    if name == "formal":
        width, height, fps, frames = (
            FORMAL_WIDTH,
            FORMAL_HEIGHT,
            FORMAL_FPS,
            FORMAL_FRAMES,
        )
    elif name == "preview":
        width, height, fps, frames = (
            PREVIEW_WIDTH,
            PREVIEW_HEIGHT,
            PREVIEW_FPS,
            PREVIEW_FRAMES,
        )
    else:
        raise ValueError(f"unsupported render profile: {name}")
    return OrderedDict(
        [
            ("name", name),
            ("width", width),
            ("height", height),
            ("fps", fps),
            ("frames", frames),
            ("duration_seconds", frames / fps),
            ("supersample", SUPERSAMPLE),
        ]
    )


def style_dict(style: ClockStyle) -> dict[str, Any]:
    value = asdict(style)
    for key in tuple(value):
        if key.endswith("_rgb"):
            value[key] = list(value[key])
    return value


def candidate_configuration(index: int, profile_name: str) -> OrderedDict[str, Any]:
    candidate = candidate_mapping(index)
    return OrderedDict(
        [
            ("candidate_index", index),
            ("candidate_id", candidate_id(index)),
            ("start_time_seconds", candidate.start_time_seconds),
            ("start_time_hms", time_label(candidate.start_time_seconds)),
            ("target_time_seconds", candidate.target_time_seconds),
            ("target_time_hms", time_label(candidate.target_time_seconds)),
            ("shift_minutes", candidate.shift_minutes),
            ("direction", candidate.direction),
            ("style", style_dict(candidate.style)),
            ("render_profile", render_profile(profile_name)),
        ]
    )


def candidate_configuration_sha256(index: int, profile_name: str) -> str:
    return sha256_json(candidate_configuration(index, profile_name))
