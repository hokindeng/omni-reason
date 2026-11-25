"""Frozen Task_306 analytical scene and render configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_306"
TASK_NAME = "laser_reflection_path_prediction"
PIPELINE_NAME = "task306-analytic-laser-raytracer"
PIPELINE_VERSION = "0.2.0"
EXPECTED_FULL_SAMPLES = 10_000
SEED_BASE = 306_000_000
PYTHON_VERSION = "3.12.11"
PILLOW_VERSION = "11.3.0"
IMAGEIO_FFMPEG_VERSION = "0.6.0"
FFMPEG_VERSION = "7.0.2-static"
X264_CRF = 0
FFMPEG_LINUX_AMD64_SHA256 = (
    "e7e7fb30477f717e6f55f9180a70386c62677ef8a4d4d1a5d948f4098aa3eb99"
)
BASE_IMAGE = (
    "python:3.12.11-slim-bookworm@"
    "sha256:c00fc7b44d844b6da22861ec24af43968a5200eac4ec607b4725d585165d6b49"
)

PROMPT = (
    "The laser emitter lights up and starts firing an invisible beam. Predict the beam's "
    "full path: from the moment the emitter turns on, draw the beam propagating at constant "
    "speed, reflecting off each mirror with the angle of reflection equal to the angle of "
    "incidence, stopping when it is absorbed or leaves the scene, and lighting up the target "
    "if it is hit. Keep the traveled path visible and everything else in the scene unchanged."
)

WIDTH = 256
HEIGHT = 256
FPS = 10
NUM_FRAMES = 32
EMITTER_ON_FRAME = 8
BEAM_SPEED_PX_PER_FRAME = 26.0
MAX_VISIBLE_DISTANCE = BEAM_SPEED_PX_PER_FRAME * (NUM_FRAMES - EMITTER_ON_FRAME)
MIN_DECODED_PSNR_DB = 30.0
MAX_DECODED_OUTSIDE_MEAN_ABS = 0.75
PRESERVATION_MASK_DILATION = 17
FIELD_MIN = 12.0
FIELD_MAX = 243.0
BOUNCE_MARGIN = 31.0
TERMINAL_MARGIN = 20.0
MAX_REFLECTIONS = 6
MIN_MIRRORS = 2
MAX_MIRRORS = 8
MIRROR_LENGTH = 42.0
MIRROR_HALF_LENGTH = MIRROR_LENGTH / 2.0
TARGET_RADIUS = 9.0
RAY_EPSILON = 1e-7
GEOMETRY_TOLERANCE = 1e-6
ANGLE_PRECISION_DEGREES = (15.0, 5.0, 1.0)

CANONICAL_FILES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
)
LOCAL_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/local/Task_306_laser_reflection_path_prediction"
)
VALIDATION_S3_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_306_laser_reflection_path_prediction/runs"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_306_laser_reflection_path_prediction/"
)

# Fixed G0 palette: no external images, fonts, or other visual assets.
COLORS = {
    "outside": (13, 17, 27),
    "field": (28, 35, 50),
    "grid": (38, 47, 65),
    "border": (117, 132, 158),
    "emitter": (104, 119, 145),
    "emitter_dark": (45, 54, 70),
    "indicator_off": (74, 42, 45),
    "indicator_on": (255, 69, 58),
    "mirror_back": (45, 69, 86),
    "mirror_face": (180, 235, 255),
    "absorber": (19, 22, 29),
    "absorber_stripe": (92, 82, 55),
    "target_off": (70, 94, 105),
    "target_ring": (102, 219, 192),
    "target_on": (88, 255, 126),
    # Keep thin beam edges within the frozen RGB PSNR floor after mandatory
    # browser-compatible yuv420p chroma subsampling.
    "beam_outer": (227, 86, 73),
    "beam_inner": (248, 223, 138),
}

# All feasible (reflection_count, mirror_count) cells. Every 960 consecutive
# candidates covers each cell, outcome slot, and precision tier exactly once.
DIFFICULTY_CELLS = tuple(
    (reflection_count, mirror_count)
    for reflection_count in range(1, MAX_REFLECTIONS + 1)
    for mirror_count in range(max(MIN_MIRRORS, reflection_count), MAX_MIRRORS + 1)
)
STRATIFICATION_PERIOD = 10 * len(DIFFICULTY_CELLS) * len(ANGLE_PRECISION_DEGREES)


@dataclass(frozen=True)
class CandidateStratum:
    outcome: str
    reflection_count: int
    mirror_count: int
    angle_precision_degrees: float
    outcome_slot: int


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
    offset = candidate_index % STRATIFICATION_PERIOD
    outcome_slot = offset % 10
    cell_index = (offset // 10) % len(DIFFICULTY_CELLS)
    precision_index = offset // (10 * len(DIFFICULTY_CELLS))
    reflection_count, mirror_count = DIFFICULTY_CELLS[cell_index]
    outcome = (
        "target"
        if outcome_slot < 8
        else ("absorber" if outcome_slot == 8 else "boundary")
    )
    return CandidateStratum(
        outcome=outcome,
        reflection_count=reflection_count,
        mirror_count=mirror_count,
        angle_precision_degrees=ANGLE_PRECISION_DEGREES[precision_index],
        outcome_slot=outcome_slot,
    )
