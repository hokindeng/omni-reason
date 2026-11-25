"""Frozen Task 585 task, source, and output constants."""

from __future__ import annotations

TASK_ID = "Task_585"
TASK_NAME = "laia_trajectory_preserving_clear_to_hard_rain_driving_translation"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.1.1"
DATASET = "LAIA v1.0"
DATASET_PAGE = "https://cloningdcb.org/"
OFFICIAL_PACKAGE_ROOT = "https://datasets.cvc.uab.es/ted/"

BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
CLEAR_RAW_PREFIX = (
    "raw/taxonomy/Task_6_autonomous_driving_object_recognition_data-pipeline/"
    "datasets/laia/archives/"
)
RAIN_RAW_PREFIX = (
    "raw/taxonomy/Task_585_laia_trajectory_preserving_clear_to_hard_rain_"
    "driving_translation_data-pipeline/laia/archives/"
)

PROMPT = (
    "Transform this clear-weather driving video into the corresponding heavy-rain "
    "driving video. Keep the road scene, all vehicles and their trajectories, "
    "camera motion, geometry, frame count, frame order, and timing exactly unchanged."
)
FPS = 10
WINDOW_FRAMES = 81
EXPECTED_GROUPS = 131
EXPECTED_PAIRED_FRAMES = 1_326_336
EXPECTED_SAMPLES = 16_312
VALIDATION_SAMPLES = 8


def canonical_sample_id(ordinal: int) -> str:
    if not 0 <= ordinal < EXPECTED_SAMPLES:
        raise ValueError("ordinal outside the frozen Task 585 census")
    return f"{TASK_SLUG}_{ordinal:09d}"


def clear_archive_name(source_id: str) -> str:
    return f"{source_id}_RGB_Central_ClearNoon.tar.gz"


def rain_archive_name(source_id: str) -> str:
    return f"{source_id}_RGB_Central_HardRainNoon.tar.gz"
