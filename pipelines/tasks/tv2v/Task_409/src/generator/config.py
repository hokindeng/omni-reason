"""Frozen Task_409 analytical and rendering configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_409"
TASK_NAME = "communicating_vessels_water_level"
PIPELINE_NAME = "task409-analytic-communicating-vessels"
PIPELINE_VERSION = "0.2.0"
EXPECTED_FULL_SAMPLES = 10_000
SEED_BASE = 409_000_000

PYTHON_VERSION = "3.12.11"
PILLOW_VERSION = "11.3.0"
IMAGEIO_FFMPEG_VERSION = "0.6.0"
FFMPEG_VERSION = "7.0.2-static"
FFMPEG_LINUX_AMD64_SHA256 = (
    "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
)
BASE_IMAGE = (
    "python:3.12.11-slim-bookworm@"
    "sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49"
)

PROMPT = (
    "Water is being poured into one branch of the connected vessels at a constant "
    "rate. Continue the process: let the water flow through the base so that all "
    "branches rise together toward the same height, with narrower branches rising "
    "faster but never ending higher, and when pouring stops, settle every branch at "
    "exactly the same level determined by the total volume. Keep everything else in "
    "the scene unchanged."
)

WIDTH = 384
HEIGHT = 320
FPS = 12
FRAME_DT = 1.0 / FPS
INPUT_FRAMES = 24
TARGET_FRAMES = 48
TOTAL_FRAMES = INPUT_FRAMES + TARGET_FRAMES
PIPE_MOVE_END_FRAME = 5
POUR_START_FRAME = 7
POUR_STOP_MIN_FRAME = 40
POUR_STOP_MAX_FRAME = 44
FORCE_SETTLE_FRAME = TOTAL_FRAMES - 10
RELAXATION_TAU_SECONDS = 1.15
ROOT_ITERATIONS = 64
WIDTH_VALIDATION_SAMPLES = 257
MIN_INPUT_CUT_LEVEL_SPREAD = 6.0
MIN_NARROW_WIDE_RESPONSE_RATIO = 1.35
VOLUME_TOLERANCE = 1e-6
HEIGHT_TOLERANCE = 1e-8
MIN_DECODED_PSNR_DB = 30.0
FULL_CODEC_CENSUS_MIN_INPUT_PSNR_DB = 34.446894
FULL_CODEC_CENSUS_MIN_TARGET_PSNR_DB = 33.473114
FULL_CODEC_CENSUS_MIN_PSNR_CANDIDATE_INDEX = 4402
FULL_CODEC_CENSUS_MAX_DECODED_FINAL_STATIC_MEAN_ABS = 0.624373
FULL_CODEC_CENSUS_MAX_STATIC_CANDIDATE_INDEX = 8194
FULL_CODEC_CENSUS_OVER_HALF_COUNT = 214
MAX_DECODED_FINAL_STATIC_MEAN_ABS = 0.63

FLOOR_Y = 276.0
CONNECTOR_TOP_Y = 276
CONNECTOR_BOTTOM_Y = 294
RIM_HEIGHT_MIN = 166.0
RIM_HEIGHT_MAX = 214.0
BRANCH_CENTER_LEFT = 46.0
BRANCH_CENTER_RIGHT = 338.0
WALL_WIDTH = 3

CANONICAL_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
LOCAL_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/local/Task_409_communicating_vessels_water_level"
)
VALIDATION_S3_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_409_communicating_vessels_water_level/runs"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_409_communicating_vessels_water_level/"
)

DIFFICULTIES = ("easy", "medium", "hard")
BRANCH_COUNTS = (2, 3, 4, 5)
OUTCOME_SLOTS_PER_CELL = 20
OVERFLOW_SLOTS_PER_CELL = 3
CELL_COUNT = len(BRANCH_COUNTS) * len(DIFFICULTIES)
STRATIFICATION_PERIOD = CELL_COUNT * OUTCOME_SLOTS_PER_CELL
LEGACY_COMPATIBLE_SAMPLES = 1_200
EXTENSION_BASE_CELL_SAMPLES = 733
EXTENSION_OVERFLOW_SAMPLES_PER_CELL = 110
FULL_EXTRA_CELL_INDICES = (0, 4, 8, 9)
EXPECTED_OVERFLOW_SAMPLES = 1_500
EXPECTED_RETAINED_SAMPLES = 8_500
GATE_B_INDICES = (0, 23, 80, 103, 160, 203, 4999, 9999)
D3_INDICES = (0, 4999, 9999)

COLORS = {
    "background": (13, 19, 29),
    "panel": (22, 31, 45),
    "grid": (37, 49, 66),
    "glass_shadow": (49, 65, 82),
    "glass": (175, 205, 222),
    "glass_highlight": (226, 241, 248),
    "water": (38, 137, 211),
    "water_dark": (23, 91, 151),
    "water_surface": (130, 219, 255),
    "water_glint": (193, 239, 255),
    "pipe": (193, 151, 62),
    "pipe_dark": (96, 72, 33),
    "nozzle": (231, 196, 106),
    "flow_marker": (173, 232, 255),
    "spill": (77, 183, 242),
}


@dataclass(frozen=True)
class CandidateStratum:
    branch_count: int
    difficulty: str
    overflow: bool
    outcome_slot: int
    cell_index: int


def candidate_seed(candidate_index: int) -> int:
    if not 0 <= candidate_index < EXPECTED_FULL_SAMPLES:
        raise ValueError(f"candidate index must be in 0..{EXPECTED_FULL_SAMPLES - 1}")
    return SEED_BASE + candidate_index


def candidate_id(candidate_index: int) -> str:
    return f"analytic-seed-{candidate_seed(candidate_index):012d}"


def sample_id(candidate_index: int) -> str:
    candidate_seed(candidate_index)
    return f"{TASK_ID}_{TASK_NAME}_{candidate_index:09d}"


def candidate_stratum(candidate_index: int) -> CandidateStratum:
    candidate_seed(candidate_index)
    if candidate_index < LEGACY_COMPATIBLE_SAMPLES:
        offset = candidate_index % STRATIFICATION_PERIOD
        outcome_slot = offset % OUTCOME_SLOTS_PER_CELL
        cell_index = offset // OUTCOME_SLOTS_PER_CELL
        overflow = outcome_slot < OVERFLOW_SLOTS_PER_CELL
    else:
        extension_index = candidate_index - LEGACY_COMPATIBLE_SAMPLES
        base_extension_count = EXTENSION_BASE_CELL_SAMPLES * CELL_COUNT
        if extension_index < base_extension_count:
            cell_index = extension_index % CELL_COUNT
            cell_ordinal = extension_index // CELL_COUNT
        else:
            extra_index = extension_index - base_extension_count
            cell_index = FULL_EXTRA_CELL_INDICES[extra_index]
            cell_ordinal = EXTENSION_BASE_CELL_SAMPLES

        cell_extension_count = EXTENSION_BASE_CELL_SAMPLES + int(
            cell_index in FULL_EXTRA_CELL_INDICES
        )
        overflows_before = (
            cell_ordinal * EXTENSION_OVERFLOW_SAMPLES_PER_CELL
            // cell_extension_count
        )
        overflows_through = (
            (cell_ordinal + 1) * EXTENSION_OVERFLOW_SAMPLES_PER_CELL
            // cell_extension_count
        )
        overflow = overflows_through > overflows_before
        if overflow:
            outcome_slot = (overflows_through - 1) % OVERFLOW_SLOTS_PER_CELL
        else:
            retained_ordinal = cell_ordinal - overflows_before
            outcome_slot = OVERFLOW_SLOTS_PER_CELL + retained_ordinal % (
                OUTCOME_SLOTS_PER_CELL - OVERFLOW_SLOTS_PER_CELL
            )

    branch_index = cell_index // len(DIFFICULTIES)
    difficulty_index = cell_index % len(DIFFICULTIES)
    return CandidateStratum(
        branch_count=BRANCH_COUNTS[branch_index],
        difficulty=DIFFICULTIES[difficulty_index],
        overflow=overflow,
        outcome_slot=outcome_slot,
        cell_index=cell_index,
    )
