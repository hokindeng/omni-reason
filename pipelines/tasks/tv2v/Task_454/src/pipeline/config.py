"""Frozen Task_454 constants."""

from __future__ import annotations


TASK_ID = "Task_454"
TASK_NAME = "libero_language_conditioned_video_continuation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
DATASET_NAME = "LIBERO"
SOURCE_REPOSITORY = "yifengzhu-hf/LIBERO-datasets"
SOURCE_REVISION = "f13aa24a3da8c43c7225569f28c562979fa0e35a"
LIBERO_CODE_REVISION = "8f1084e3132a39270c3a13ebe37270a43ece2a01"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_454_libero_language_conditioned_video_continuation_data-pipeline/"
)
RAW_MANIFEST_KEY = RAW_PREFIX + "_RAW_SOURCE_MANIFEST.json"
RAW_MANIFEST_VERSION_ID = "66onsDhCd3v.0GNAJS0L53Zyr1Q5AATt"
RAW_MANIFEST_DIGEST = "c26f889789281f5787e64da269f4250567e169bfddeee3e187d3dc952564b6c5"
OWNER_TAG = "task-owner"
HUMAN_EVALUATOR_LOGIN = "human-reviewer"

SOURCE_FPS = 20
SOURCE_WIDTH = 128
SOURCE_HEIGHT = 128
INPUT_FRAMES = 20
CAMERA_DATASET = "agentview_rgb"
SOURCE_TO_OUTPUT_TRANSFORM = "vertical-flip"
OUTPUT_IMAGE_CONVENTION = "opencv"
EXPECTED_HDF5_COUNT = 130
EXPECTED_DEMOS_PER_FILE = 50
EXPECTED_CANDIDATES = 6500
EXPECTED_SUITES = {
    "libero_10": 10,
    "libero_90": 90,
    "libero_goal": 10,
    "libero_object": 10,
    "libero_spatial": 10,
}
