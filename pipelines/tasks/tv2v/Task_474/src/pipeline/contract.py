from __future__ import annotations

import hashlib

TASK_ID = "Task_474"
TASK_NAME = "stereo_pair_temporal_desynchronization_correction"
PIPELINE_VERSION = "0.2.0"
# The scene roster and split remain the source-only 0.1.0 census. The revised
# temporal contract is a new identity domain because its Input/Target media,
# window starts, and offset mapping are substantively different.
SELECTION_POLICY_VERSION = "0.1.0"
TEMPORAL_POLICY_VERSION = "0.2.0"
OFFSET_POLICY_VERSION = TEMPORAL_POLICY_VERSION
DATASET_RELEASE = "1.2.0"
DATASET_REVISION = "ae4aad824b88e7076172d8901cbe70fd649583bc"
SAMPLE_REVISION = "fcfa876d67c7fd40e0683583c21a4c58d4b46c0d"
CAMERAS = ("cam_00", "cam_01")
SOURCE_FRAMES = 81
SOURCE_FPS = 15.0
CLIP_FRAMES = 20
INPUT_FRAMES = 28
CONTEXT_MARGIN = 4
WINDOW_STARTS = (8, 44)
OFFSETS = (-4, -3, -2, 2, 3, 4)
PANEL_SIZE = (512, 512)
OUTPUT_SIZE = (1024, 512)
PROMPT = (
    "Use the temporal context in this 28-frame side-by-side stereo RGB video to output the "
    "correctly synchronized 20-frame center segment. The left panel is cam_00 and the right "
    "panel is cam_01. Treat the left-panel timeline as the timing reference and re-align the "
    "right-panel frames so both panels show the same source moment in every output frame. "
    "Output the source moments corresponding to input frames 5 through 24 of the left panel, "
    "counting from 1. Keep cam_00 on the left and cam_01 on the right, and preserve each "
    "camera's distinct viewpoint, RGB appearance, motion continuity, and chronological order. "
    "Use only frames present in the input. Do not copy either view into the other, synthesize "
    "frames or viewpoints, swap panels, wrap, pad, freeze, or duplicate boundary frames."
)


def offset_identity(scene_path: str, start: int) -> str:
    return (
        f"{OFFSET_POLICY_VERSION}|{scene_path}|target_start={start}|"
        f"input_frames={INPUT_FRAMES}|target_frames={CLIP_FRAMES}|"
        f"context_margin={CONTEXT_MARGIN}"
    )


def offset_for(scene_path: str, start: int) -> int:
    if start not in WINDOW_STARTS:
        raise ValueError(f"unsupported window start: {start}")
    digest = hashlib.sha256(offset_identity(scene_path, start).encode()).digest()
    return OFFSETS[int.from_bytes(digest[:8], "big") % len(OFFSETS)]


def source_support(start: int) -> tuple[int, int]:
    """Inclusive union of all possible Input and Target source frames."""
    first = start - CONTEXT_MARGIN + min(0, min(OFFSETS))
    last = start - CONTEXT_MARGIN + INPUT_FRAMES - 1 + max(0, max(OFFSETS))
    return first, last


def target_indexes(start: int) -> tuple[int, ...]:
    indexes = tuple(range(start, start + CLIP_FRAMES))
    if indexes[0] < 0 or indexes[-1] >= SOURCE_FRAMES:
        raise ValueError("target would exceed the source scene")
    return indexes


def input_left_indexes(start: int) -> tuple[int, ...]:
    indexes = tuple(range(start - CONTEXT_MARGIN, start - CONTEXT_MARGIN + INPUT_FRAMES))
    if indexes[0] < 0 or indexes[-1] >= SOURCE_FRAMES:
        raise ValueError("left context would exceed the source scene")
    return indexes


def shifted_indexes(start: int, offset: int) -> tuple[int, ...]:
    if offset not in OFFSETS:
        raise ValueError(f"unsupported offset: {offset}")
    indexes = tuple(index + offset for index in input_left_indexes(start))
    if indexes[0] < 0 or indexes[-1] >= SOURCE_FRAMES:
        raise ValueError("shift would require wrap, padding, or extrapolation")
    return indexes


def target_positions_in_input(start: int, offset: int) -> tuple[int, ...]:
    input_right = shifted_indexes(start, offset)
    positions = tuple(input_right.index(index) for index in target_indexes(start))
    if len(positions) != CLIP_FRAMES:
        raise ValueError("not every Target cam_01 frame is present in Input")
    return positions


def sample_key(scene_path: str, start: int) -> str:
    return hashlib.sha256(f"{scene_path}|{start}".encode()).hexdigest()
