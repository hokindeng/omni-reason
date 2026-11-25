"""Frozen Task_406 media contract and deterministic candidate mapping."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

TASK_ID = "Task_406"
TASK_NAME = "paper_folding_punch_unfolding"
PIPELINE_NAME = f"{TASK_NAME}_data-generator"
PIPELINE_VERSION = "0.4.0"
GEOMETRY_VERSION = "task406-layered-reflections/1"
RENDER_VERSION = "task406-topdown-paper-renderer/1"

PROMPT = (
    "The paper has been folded step by step and punched. Continue the video: unfold the "
    "paper step by step in the exact reverse order of the folds, keeping each unfolding "
    "motion smooth, until it lies completely flat and reveals the full pattern of holes, "
    "with every hole placed at the mirror positions determined by the folds it passed "
    "through. Keep everything else in the scene unchanged.\n"
)

WIDTH = 384
HEIGHT = 384
FPS = 12
PREFIX_STABLE_CANDIDATES = 1296
MAX_CANDIDATES = 10_000
JOINT_CELL_COUNT = 4 * 3 * 3 * 2
BASE_SEED = 406_000_000
PAPER_MARGIN_PX = 42
PAPER_SIDE_PX = 300
HOLE_RADIUS = 0.009
MIN_FOLDED_VISIBLE_AREA = 0.025
MIN_CREASE_CLEARANCE = 0.012

CANONICAL_ENCODER_PLATFORM = "linux-x86_64"
CANONICAL_FFMPEG_SHA256 = "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"

INITIAL_HOLD_FRAMES = 8
CREASE_PREVIEW_FRAMES = 3
FOLD_MOTION_FRAMES = 13
POST_FOLD_HOLD_FRAMES = 3
PUNCH_APPROACH_FRAMES = 3
PUNCH_MOTION_FRAMES = 5
POST_PUNCH_HOLD_FRAMES = 2
INPUT_FINAL_HOLD_FRAMES = 12
TARGET_INITIAL_HOLD_FRAMES = 8
TARGET_FINAL_HOLD_FRAMES = 12

ENCODER_SPEC = (
    "imageio-ffmpeg/0.6.0;libx264;rgb24-to-yuv420p;qp=0;preset=medium;"
    "threads=1;gop=1;bframes=0;metadata=none;faststart;"
    f"platform={CANONICAL_ENCODER_PLATFORM};ffmpeg_sha256={CANONICAL_FFMPEG_SHA256}"
)


@dataclass(frozen=True)
class Palette:
    name: str
    desk_rgb: tuple[int, int, int]
    desk_grid_rgb: tuple[int, int, int]
    front_rgb: tuple[int, int, int]
    front_pattern_rgb: tuple[int, int, int]
    back_rgb: tuple[int, int, int]
    back_pattern_rgb: tuple[int, int, int]
    edge_rgb: tuple[int, int, int]
    crease_rgb: tuple[int, int, int]


PALETTES = (
    Palette(
        "ivory-blue",
        (54, 61, 68),
        (68, 76, 84),
        (250, 239, 203),
        (218, 198, 143),
        (104, 166, 216),
        (72, 127, 178),
        (47, 54, 61),
        (84, 90, 96),
    ),
    Palette(
        "mint-coral",
        (67, 58, 61),
        (82, 70, 73),
        (217, 247, 224),
        (151, 205, 166),
        (235, 133, 125),
        (185, 88, 84),
        (55, 49, 51),
        (90, 81, 84),
    ),
    Palette(
        "lavender-gold",
        (49, 54, 69),
        (63, 69, 86),
        (236, 226, 249),
        (187, 164, 218),
        (230, 180, 82),
        (181, 132, 44),
        (42, 46, 58),
        (79, 83, 96),
    ),
    Palette(
        "rose-teal",
        (61, 65, 60),
        (75, 80, 73),
        (252, 224, 229),
        (215, 163, 177),
        (75, 180, 172),
        (38, 132, 126),
        (47, 50, 46),
        (84, 88, 81),
    ),
    Palette(
        "cream-violet",
        (57, 55, 65),
        (72, 69, 81),
        (247, 238, 215),
        (207, 190, 151),
        (151, 126, 211),
        (107, 83, 169),
        (46, 44, 52),
        (84, 81, 93),
    ),
    Palette(
        "sky-orange",
        (55, 62, 63),
        (68, 77, 78),
        (219, 242, 250),
        (157, 204, 220),
        (231, 146, 82),
        (183, 100, 44),
        (44, 50, 51),
        (81, 89, 90),
    ),
)


@dataclass(frozen=True)
class FoldDirective:
    kind: str
    moving_sign: int
    diagonal_mode: str | None
    diagonal_variant: int | None


@dataclass(frozen=True)
class CandidatePlan:
    candidate_index: int
    candidate_id: str
    sample_id: str
    seed: int
    split: str
    fold_count: int
    punch_count: int
    terminal_fold_kind: str
    penetration_mode: str
    palette_index: int
    folds: tuple[FoldDirective, ...]

    @property
    def palette(self) -> Palette:
        return PALETTES[self.palette_index]


def stable_int(seed: int, namespace: str, upper_bound: int) -> int:
    if upper_bound <= 0:
        raise ValueError("upper_bound must be positive")
    digest = hashlib.sha256(f"{seed}:{namespace}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % upper_bound


def stable_unit(seed: int, namespace: str) -> float:
    digest = hashlib.sha256(f"{seed}:{namespace}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / float(1 << 64)


def candidate_id(candidate_index: int) -> str:
    return f"candidate-{candidate_index:09d}"


def sample_id(candidate_index: int) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def _palette_index(candidate_index: int) -> int:
    """Keep the original prefix stable and balance palettes in the extension."""
    if candidate_index < PREFIX_STABLE_CANDIDATES:
        slot = candidate_index // 4
        return (slot // 18) % len(PALETTES)
    extension_index = candidate_index - PREFIX_STABLE_CANDIDATES
    extension_block, cell_position = divmod(extension_index, JOINT_CELL_COUNT)
    return (extension_block + cell_position) % len(PALETTES)


def candidate_plan(candidate_index: int) -> CandidatePlan:
    if isinstance(candidate_index, bool) or not isinstance(candidate_index, int):
        raise TypeError("candidate_index must be an integer")
    if not 0 <= candidate_index < MAX_CANDIDATES:
        raise ValueError(f"candidate_index must be in 0..{MAX_CANDIDATES - 1}")

    seed = BASE_SEED + candidate_index
    fold_count = candidate_index % 4 + 1
    slot = candidate_index // 4
    punch_count = slot % 3 + 1
    terminal_fold_kind = ("horizontal", "vertical", "diagonal")[(slot // 3) % 3]
    penetration_mode = "all_layers" if (slot // 9) % 2 == 0 else "partial_layers"
    selected_palette_index = _palette_index(candidate_index)

    if terminal_fold_kind == "horizontal":
        kinds = [
            "horizontal" if (fold_count - 1 - index) % 2 == 0 else "vertical"
            for index in range(fold_count)
        ]
    elif terminal_fold_kind == "vertical":
        kinds = [
            "vertical" if (fold_count - 1 - index) % 2 == 0 else "horizontal"
            for index in range(fold_count)
        ]
    else:
        first_axis = (
            "horizontal" if stable_int(seed, "diagonal-prefix-axis", 2) == 0 else "vertical"
        )
        second_axis = "vertical" if first_axis == "horizontal" else "horizontal"
        kinds = [first_axis if index % 2 == 0 else second_axis for index in range(fold_count - 1)]
        kinds.append("diagonal")

    folds: list[FoldDirective] = []
    for index, kind in enumerate(kinds):
        moving_sign = -1 if stable_int(seed, f"fold:{index}:moving-side", 2) == 0 else 1
        diagonal_mode: str | None = None
        diagonal_variant: int | None = None
        if kind == "diagonal":
            diagonal_mode = "full_bisector" if fold_count == 1 else "corner_flap"
            diagonal_variant = stable_int(
                seed,
                f"fold:{index}:diagonal-variant",
                2 if diagonal_mode == "full_bisector" else 4,
            )
            if diagonal_mode == "corner_flap":
                moving_sign = -1
        folds.append(
            FoldDirective(
                kind=kind,
                moving_sign=moving_sign,
                diagonal_mode=diagonal_mode,
                diagonal_variant=diagonal_variant,
            )
        )

    split_digit = candidate_index % 10
    split = "train" if split_digit < 8 else "validation" if split_digit == 8 else "test"
    return CandidatePlan(
        candidate_index=candidate_index,
        candidate_id=candidate_id(candidate_index),
        sample_id=sample_id(candidate_index),
        seed=seed,
        split=split,
        fold_count=fold_count,
        punch_count=punch_count,
        terminal_fold_kind=terminal_fold_kind,
        penetration_mode=penetration_mode,
        palette_index=selected_palette_index,
        folds=tuple(folds),
    )


def input_frame_count(plan: CandidatePlan) -> int:
    per_fold = CREASE_PREVIEW_FRAMES + FOLD_MOTION_FRAMES + POST_FOLD_HOLD_FRAMES
    per_punch = PUNCH_APPROACH_FRAMES + PUNCH_MOTION_FRAMES + POST_PUNCH_HOLD_FRAMES
    return (
        INITIAL_HOLD_FRAMES
        + plan.fold_count * per_fold
        + plan.punch_count * per_punch
        + INPUT_FINAL_HOLD_FRAMES
    )


def target_frame_count(plan: CandidatePlan) -> int:
    per_unfold = CREASE_PREVIEW_FRAMES + FOLD_MOTION_FRAMES + POST_FOLD_HOLD_FRAMES
    return TARGET_INITIAL_HOLD_FRAMES + plan.fold_count * per_unfold + TARGET_FINAL_HOLD_FRAMES
