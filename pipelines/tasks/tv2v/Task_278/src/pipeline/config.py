"""Frozen Task 278 behavior and media parameters."""

from __future__ import annotations

TASK_ID = "Task_278"
TASK_NAME = "action-conditioned_gameplay_stutter_repair"
TASK_DIRECTORY_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "3.0.1"

DATASET_NAME = "acvlab/ABot-World-Explorer-500h"
DATASET_REVISION = "7337b5b5bdd5c7f8ccd83f8c6f4868be84d64c76"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_278_action-conditioned_gameplay_stutter_repair_data-pipeline"
)
RAW_BUNDLE_KEY = f"{RAW_S3_URI}/_source_bundle_full-{DATASET_REVISION}.json"
RAW_BUNDLE_SHA256 = (
    "57078a6ed2d599a915d8d8c7c2adb691e47fc47b4ad413b15c377d3665ab1276"
)
RAW_BUNDLE_VERSION_ID = "_nCpuIl7JlQ33nYYzKgpfMuJZAzOh0kI"
SOURCE_SPLIT = "train"
VALIDATION_S3_ROOT = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs"
CENSUS_S3_ROOT = f"{VALIDATION_S3_ROOT}/candidate-census"
TRAINING_FEATURE_CENSUS_S3_ROOT = f"{VALIDATION_S3_ROOT}/training-feature-census"
TRAINING_SELECTION_S3_ROOT = f"{VALIDATION_S3_ROOT}/training-selection"
FINAL_S3_URI = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}"

FULL_CENSUS_RUN_ID = (
    "8375e67ff5e6d7d933fb25bd5195d25899559d94492c5c99c7db7b499023e3a3"
)
FULL_CENSUS_EPISODE_AUDIT_URI = (
    f"{CENSUS_S3_ROOT}/{FULL_CENSUS_RUN_ID}/merged/episode-audit.jsonl"
)
FULL_CENSUS_CANDIDATE_LEDGER_URI = (
    f"{CENSUS_S3_ROOT}/{FULL_CENSUS_RUN_ID}/merged/candidate-ledger.jsonl"
)
FULL_CENSUS_CANDIDATE_LEDGER_SHA256 = (
    "fd1f4456031c28cee05b59779ac496db83e278293c2e4c211b63cb86485d02bb"
)
FULL_CENSUS_CANDIDATE_LEDGER_VERSION_ID = "iQUUmXXGF_rIMw_C6j0Hj4Vf77xPLIx0"
FULL_CENSUS_EPISODE_AUDIT_SHA256 = (
    "5c332cc051e203209a26f45be288445a43c9557a0da947fd680b0b1c004a3d43"
)
FULL_CENSUS_EPISODE_AUDIT_VERSION_ID = "NWSwZxIRHHAbUj9pgRlohEfqmzBz3o6w"
EXPECTED_FULL_CANDIDATES = 672_511
EXPECTED_STRUCTURAL_WINDOWS = 680_478
EXPECTED_BLOCKED_WINDOWS = 7_967

WINDOW_FRAMES = 81
WINDOW_STRIDE = 81
FREEZE_LENGTHS = (8, 12, 16)
MIN_EDGE_CONTEXT = 16
FREEZE_START_ALIGNMENT = 4
FPS = 30
WIDTH = 1920
HEIGHT = 1080

MOTION_THUMBNAIL_WIDTH = 96
MOTION_THUMBNAIL_HEIGHT = 54
MOTION_SAMPLE_STEP = 8
MIN_INTERVAL_MEAN_MAD = 0.35

OUTPUT_CODEC = "libx264"
OUTPUT_PIXEL_FORMAT = "yuv420p"
OUTPUT_QP = "30"
OUTPUT_QP_CANDIDATES = ("30", "31", "32", "33", "34")
OUTPUT_PRESET = "medium"
OUTPUT_GOP_SIZE = WINDOW_FRAMES + 1
OUTPUT_MAX_BYTES = 8 * 1024 * 1024

CONTROL_ORDER = ("W", "A", "S", "D", "Q", "E", "I", "J", "K", "L", "Space")
LOCOMOTION_KEYS = frozenset(("W", "A", "S", "D", "Q", "E"))
ROTATION_KEYS = frozenset(("I", "J", "K", "L"))
EXPECTED_CONTROL_SCHEME = "WASD_QE_locomotion_IJKL_rotation"
EXPECTED_SOURCE_EPISODES = 30_969
EXPECTED_SOURCE_OFFICIAL_OBJECTS = 61_943
EXPECTED_SOURCE_OFFICIAL_BYTES = 2_743_995_719_888
SAMPLE_INDEX_EPISODE_FACTOR = 100
MAX_FULL_SHARDS = 64
MAX_GENERATION_WORKERS = 64

PROMPT_INTERVAL_PREFIX = "Repair the frozen interval at zero-based frames "
PROMPT_PRESERVATION = (
    "Preserve all other frames and return the same 81-frame, 30 fps, "
    "1920x1080 timeline."
)

CONTROL_DESCRIPTIONS = {
    "W": "move forward",
    "A": "move left",
    "S": "move backward",
    "D": "move right",
    "I": "look up",
    "J": "look left",
    "K": "look down",
    "L": "look right",
}

REQUIRED_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


def validation_s3_uri(generation_run_id: str) -> str:
    return f"{VALIDATION_S3_ROOT}/{generation_run_id}/gate-b"
