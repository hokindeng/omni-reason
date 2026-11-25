"""Frozen Task 444 source identity and task contract."""

from __future__ import annotations

TASK_ID = "Task_444"
TASK_NAME = "text_guided_directional_relighting"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.2"

DATASET = "RefVideo6M/RefVideo6M"
SOURCE_REVISION = "156c2cff5e537a788f1c6aaccfe08235093aec66"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = f"raw/taxonomy/RefVideo6M/revision_{SOURCE_REVISION}/videos/"
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"
EXPECTED_ARCHIVES = 562
EXPECTED_ZIP_BYTES = 1_940_551_347_469
GATE_B_ARCHIVE_START = 0
GATE_B_ARCHIVE_END = 197
GATE_B_ARCHIVES = GATE_B_ARCHIVE_END - GATE_B_ARCHIVE_START + 1

INVENTORY_SCHEMA = "task444-refvideo6m-source-inventory/1"
INVENTORY_BUILDER = "refvideo6m-direction-inventory/2"
INVENTORY_SCOPE_LOCAL = "local-inspection"
INVENTORY_SCOPE_GATE_B = "gate-b-validation"
INVENTORY_SCOPE_FULL = "full-generation"
DIRECTION_PARSER = "white-arrow-centroid-pca/3"
PROMPT_POLICY = "source-relight-instruction-plus-screen-space-light-source-direction/1"

SOURCE_EXCLUSION_POLICY = "task444-owner-source-quality-exclusion/1"
EXCLUDED_SOURCE_INPUTS = (
    {
        "input_size": 14_756_826,
        "input_crc32": 2_004_283_625,
        "input_sha256": (
            "0fca87657262dcedeb8da188ecd1ecb1eb7d8aaef9a6acae56fdededa7370b0c"
        ),
        "owner_decision_date": "2026-09-15",
        "reason": "owner-rejected-severe-source-noise",
    },
)

VALIDATION_MIN_SAMPLES = 6
VALIDATION_MAX_SAMPLES = 8
