"""Frozen Task 7 source and identity constants."""

from __future__ import annotations

TASK_ID = "Task_7"
TASK_NAME = "reference_guided_global_style_transfer"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
DATASET = "RefVideo-6M"
REVISION = "156c2cff5e537a788f1c6aaccfe08235093aec66"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = f"raw/taxonomy/RefVideo6M/revision_{REVISION}/videos/"
FIRST_PURE_STYLE_SHARD = 167
LAST_PURE_STYLE_SHARD = 500
EXPECTED_STYLE_SHARDS = LAST_PURE_STYLE_SHARD - FIRST_PURE_STYLE_SHARD + 1
STRUCTURAL_CANDIDATE_COUNT = 79_342
EXPECTED_FULL_UNITS = 79_338
PRE_GENERATION_EXCLUSION_COUNT = STRUCTURAL_CANDIDATE_COUNT - EXPECTED_FULL_UNITS
SOURCE_INVENTORY_SHA256 = (
    "a38a67981b46fc14b599113a6e60b9a199b196d9045cc5d910fac278cb7b13f2"
)
ACCEPTED_IDENTITY_SHA256 = (
    "7aebf2dfc7fd5357c0acc52a814d3e571a6907703b3f63fec6f125e73b22e917"
)
ADMISSION_POLICY_SHA256 = (
    "d24138631361a1e0eeccd8d1ced50658fad11191397b0f147f3229e6eee3358e"
)
COMPLETE_AUDIT_FILE_SHA256 = (
    "57420b12b4aa5cc796164cae55c2c41059535d6f2da30cdd1ec6a61dddfda14c"
)
REFERENCE_PATH = "reference/reference_image1.jpeg"
SELECTION_SCHEMA = "rv2v-task7-validation-selection/1"
FULL_MANIFEST_SCHEMA = "rv2v-task7-full-manifest/1"
GENERATION_RECEIPT_SCHEMA = "rv2v-task7-generation-receipt/1"
FULL_GENERATION_RECEIPT_SCHEMA = "rv2v-task7-full-generation-receipt/1"
AUDIT_SCHEMA = "rv2v-task7-validation-audit/1"
VALIDATION_SAMPLE_COUNT = 8
VALIDATION_URI_ROOT = f"s3://__OMNI_RV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs/"
FINAL_URI_ROOT = f"s3://__OMNI_RV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"


def canonical_sample_id(ordinal: int) -> str:
    if isinstance(ordinal, bool) or not isinstance(ordinal, int):
        raise ValueError("ordinal must be an integer")
    if ordinal < 0 or ordinal >= EXPECTED_FULL_UNITS:
        raise ValueError("ordinal must be inside the frozen Full range")
    return f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}"
