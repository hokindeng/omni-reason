"""Stable Task 17 task-level constants."""

from __future__ import annotations

TASK_ID = "Task_17"
TASK_NAME = "billiard_trajectory_prediction"
DATASET_DIRECTORY = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "simb_billiard_trajectory_prediction"
PIPELINE_VERSION = "0.4.0"

SOURCE_DATASET = "SimB (RPIN)"
RAW_URI_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_17_billiard_trajectory/simb"
RAW_SPLIT_FILENAMES = {"train": "train.hkl", "test": "test.hkl"}
CANONICAL_SPLITS = ("train", "test")
RAW_SPLIT_SAMPLE_COUNTS = {"train": 1000, "test": 1000}

# Raw ``y[t, ball]`` records the simulator state, not a bounding box. The first
# two values are position components in the 64×64 simulator canvas; the final
# two are velocity components per rendered source frame.
BALLS_PER_FRAME = 3
BALL_STATE_COMPONENTS = (
    "position_axis_0",
    "position_axis_1",
    "velocity_axis_0",
    "velocity_axis_1",
)

SOURCE_FRAMES = 100
INPUT_FRAME_START = 0
INPUT_FRAME_STOP = 50
TARGET_FRAME_START = 50
TARGET_FRAME_STOP = 100
SOURCE_HEIGHT = 64
SOURCE_WIDTH = 64
SOURCE_CHANNELS = 3
OUTPUT_HEIGHT = 256
OUTPUT_WIDTH = 256
OUTPUT_FPS = 20.0

PROMPT = (
    "Continue the billiard-ball trajectories, including cushion bounces and ball collisions."
)


def canonical_sample_position(split: str, source_index: int) -> int:
    """Return the stable one-based ID position in canonical train-then-test order."""

    if split not in CANONICAL_SPLITS:
        raise ValueError(f"unknown SimB split {split!r}")
    expected_count = RAW_SPLIT_SAMPLE_COUNTS[split]
    if not 0 <= source_index < expected_count:
        raise ValueError(
            f"{split} source index must be in [0, {expected_count}), got {source_index}"
        )
    preceding_splits = CANONICAL_SPLITS[: CANONICAL_SPLITS.index(split)]
    return sum(RAW_SPLIT_SAMPLE_COUNTS[name] for name in preceding_splits) + source_index + 1


def canonical_sample_id(split: str, source_index: int) -> str:
    """Return the globally stable Task 17 sample ID for a Raw split/index pair."""

    return f"{DATASET_DIRECTORY}_{canonical_sample_position(split, source_index):09d}"


def canonicalize_splits(splits: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """Validate a non-empty canonical-order subset without changing caller intent."""

    requested = tuple(splits)
    if not requested:
        raise ValueError("--splits must include train, test, or both")
    if len(set(requested)) != len(requested):
        raise ValueError("--splits must not repeat a split")
    if any(split not in CANONICAL_SPLITS for split in requested):
        raise ValueError("--splits accepts only train,test")
    canonical_subset = tuple(split for split in CANONICAL_SPLITS if split in requested)
    if requested != canonical_subset:
        raise ValueError("--splits must follow canonical train,test order; use train, test, or train,test")
    return requested
