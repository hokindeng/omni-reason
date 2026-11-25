"""Frozen Task_498 source and rendering constants."""

from __future__ import annotations


TASK_ID = "Task_498"
TASK_NAME = "finegym_subaction_phase_continuation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.1"
HUMAN_EVALUATOR_LOGIN = "human-reviewer"

DATASET_NAME = "FineGym v1.1"
OFFICIAL_DATASET_URL = "https://sdolivia.github.io/FineGym/"
OFFICIAL_ANNOTATION_BASE = "https://sdolivia.github.io/FineGym/resources/dataset"
OFFICIAL_ANNOTATIONS = {
    "finegym_annotation_info_v1.1.json": {
        "bytes": 13_782_247,
        "sha256": "1d775c4abb0e9d7beec4298f03a6c9d45356cce3d9b8288706d19fd1a73d1e4e",
    },
    "gym288_train_element_v1.1.txt": {
        "bytes": 1_285_846,
        "sha256": "e1a5f459a21cd4b68532bb28bf8e8b80eecd2f15a8e0b1c0d97a6edc62aad379",
    },
    "gym288_val_element.txt": {
        "bytes": 422_380,
        "sha256": "06d53cedb6edfd361ae82ab6efc3c6e5b8ca6e27ebeb61640b97fda3ef9731ce",
    },
    "gym288_categories.txt": {
        "bytes": 25_289,
        "sha256": "a1a3be890b8d46e947794902fb06bfbadd39a3ab9f18ac6a6091a8387594c6fb",
    },
    "set_categories.txt": {
        "bytes": 348,
        "sha256": "27e48dbecc34be1a06ef703ad3c8a10ea445649b3e90185f5f55569db0e3aacf",
    },
}

MIRROR_DATASET = "Lozumi/FineGym-skeleton"
MIRROR_REVISION = "8bb9b431c4213eb8f29438e41e878464c58cbcdd"
MIRROR_RGB_ROOT = "FineGym-RGB-subactions"
MIRROR_PARTS = ("part1", "part2", "part3", "part4")

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_498_finegym_subaction_phase_continuation_data-pipeline/"
)
RAW_MANIFEST_KEY = RAW_PREFIX + "_RAW_SOURCE_MANIFEST.json"
RAW_MANIFEST_VERSION_ID = "uI0ajV4_wF.rlChKaQCRo5Efqh7dg2lo"
RAW_MANIFEST_DIGEST = "0c1f8b3c0697be959e918cbc14db8730ea18fb06aae536dccac0183a73e0bd0c"
RAW_OWNER_TAG = "task-owner"

EXPECTED_TRAIN_ROWS = 29_334
EXPECTED_ELIGIBLE_SUBACTIONS = 1_427
EXPECTED_CANDIDATES = 2_853
EXPECTED_ELEMENT_LABELS = 40
EXPECTED_SOURCE_VIDEOS = 140
EXPECTED_ANNOTATION_OBJECTS = 5
EXPECTED_RAW_PAYLOAD_BYTES = 1_468_040_857

PROMPT_TEMPLATE = (
    "Continue the same vault sub-action through the remaining phases of "
    "the fine-grained element: {element_name}. Preserve the gymnast, vault "
    "table, camera viewpoint, motion direction, and action rhythm.\n"
)

VIDEO_CODEC = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
VIDEO_CRF = 18
VIDEO_PRESET = "medium"
MINIMUM_FRAMES_PER_SIDE = 1
