"""Frozen Task_662 identity, candidate, render, and timing configuration."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any


TASK_ID = "Task_662"
TASK_NAME = "contact_response_timing_repair"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
SOURCE_DATASET = f"{TASK_NAME}_procedural"
SOURCE_SPLIT = "generated"
PILLOW_VERSION = "12.3.0"

PROMPT = (
    "Repair the contact-response timing so the passive object begins moving only "
    "when the moving object first touches it. Keep the initial state, objects, "
    "camera, duration, appearance, and all other motion unchanged."
)

FORMAL_WIDTH = 320
FORMAL_HEIGHT = 240
FORMAL_FPS = 12
FORMAL_FRAMES = 60
PREVIEW_WIDTH = 256
PREVIEW_HEIGHT = 192
PREVIEW_FPS = 12
PREVIEW_FRAMES = 48
SUPERSAMPLE = 2
RESPONSE_DURATION_FRAMES = 14
DEFECTS = ("premature", "delayed")
SCENARIOS = (
    "block-left-to-right",
    "disc-right-to-left",
    "ball-top-to-bottom",
    "capsule-bottom-to-top",
)
# Owner review found the two- and four-frame defects insufficiently legible in
# ordinary complete playback. Keep only the six-frame (0.5 second) error so
# every retained candidate has an unambiguous temporal defect at 12 FPS.
TIMING_SHIFT_FRAMES = (6,)
VARIANTS_PER_CELL = 32


@dataclass(frozen=True)
class Palette:
    key: str
    background_rgb: tuple[int, int, int]
    grid_rgb: tuple[int, int, int]
    rail_rgb: tuple[int, int, int]
    driver_rgb: tuple[int, int, int]
    responder_rgb: tuple[int, int, int]
    outline_rgb: tuple[int, int, int]


@dataclass(frozen=True)
class Candidate:
    index: int
    variant: int
    seed: int
    defect: str
    scenario: str
    timing_shift_frames: int
    palette: Palette
    contact_frame: int
    response_duration_frames: int
    approach_distance_px: int
    response_distance_px: int
    object_scale: int

    @property
    def input_response_frame(self) -> int:
        sign = -1 if self.defect == "premature" else 1
        return self.contact_frame + sign * self.timing_shift_frames

    @property
    def target_response_frame(self) -> int:
        return self.contact_frame


PALETTES = (
    Palette("slate-cyan", (232, 239, 244), (211, 221, 230), (68, 82, 96), (218, 92, 64), (28, 139, 156), (25, 38, 51)),
    Palette("sand-blue", (244, 236, 219), (224, 211, 188), (91, 75, 61), (196, 80, 65), (50, 104, 166), (51, 43, 38)),
    Palette("mint-plum", (225, 240, 232), (202, 222, 210), (63, 88, 75), (224, 123, 57), (130, 72, 142), (37, 52, 45)),
    Palette("graphite-gold", (52, 61, 73), (69, 80, 94), (188, 199, 210), (229, 102, 83), (230, 181, 62), (239, 244, 248)),
)

CELLS = tuple(itertools.product(DEFECTS, SCENARIOS, TIMING_SHIFT_FRAMES, PALETTES))
EXPECTED_FULL_SAMPLES = len(CELLS) * VARIANTS_PER_CELL
SEED_BASE = 662_000_000

# Covers both defect directions, all four contact orientations, the retained
# six-frame shift, all palettes, both population boundaries, and
# early/middle/late variants.
GATE_B_REVIEW_INDICES = (0, 114, 133, 247, 298, 408, 719, 1021)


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
    cell_index = index % len(CELLS)
    variant = index // len(CELLS)
    defect, scenario, timing_shift, palette = CELLS[cell_index]
    return Candidate(
        index=index,
        variant=variant,
        seed=SEED_BASE + index,
        defect=defect,
        scenario=scenario,
        timing_shift_frames=timing_shift,
        palette=palette,
        contact_frame=21 + variant % 4,
        response_duration_frames=RESPONSE_DURATION_FRAMES,
        approach_distance_px=74 + 2 * (variant % 5),
        response_distance_px=48 + 3 * (variant % 6),
        object_scale=18 + variant % 5,
    )


def candidate_id(index: int) -> str:
    candidate = candidate_mapping(index)
    return (
        f"v{candidate.variant:02d}__{candidate.scenario}__{candidate.defect}-"
        f"{candidate.timing_shift_frames:02d}f__{candidate.palette.key}"
    )


def sample_id(index: int) -> str:
    validate_candidate_index(index)
    return f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"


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


def palette_dict(palette: Palette) -> dict[str, Any]:
    value = asdict(palette)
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
            ("variant", candidate.variant),
            ("seed", candidate.seed),
            ("defect", candidate.defect),
            ("scenario", candidate.scenario),
            ("timing_shift_frames", candidate.timing_shift_frames),
            ("contact_frame", candidate.contact_frame),
            ("input_response_frame", candidate.input_response_frame),
            ("target_response_frame", candidate.target_response_frame),
            ("response_duration_frames", candidate.response_duration_frames),
            ("approach_distance_px", candidate.approach_distance_px),
            ("response_distance_px", candidate.response_distance_px),
            ("object_scale", candidate.object_scale),
            ("palette", palette_dict(candidate.palette)),
            ("render_profile", render_profile(profile_name)),
        ]
    )


def candidate_configuration_sha256(index: int, profile_name: str) -> str:
    return sha256_json(candidate_configuration(index, profile_name))
