"""Task, source, and workflow constants."""

TASK_ID = "Task_446"
TASK_NAME = "instruction_guided_season_environment_editing"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.1.0"

DATASET = "RefVideo6M/RefVideo6M"
SOURCE_REVISION = "156c2cff5e537a788f1c6aaccfe08235093aec66"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = f"raw/taxonomy/RefVideo6M/revision_{SOURCE_REVISION}/videos/"
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"

FIRST_SOURCE_SHARD = 501
LAST_SOURCE_SHARD = 561
FIRST_FAMILY_PROMPT_ORDINAL_IN_SHARD_501 = 799
EXPECTED_SOURCE_ARCHIVES = 61
EXPECTED_FAMILY_RECORDS = 59_216
EXPECTED_ELIGIBLE_SAMPLES = 7_751
INVENTORY_SCHEMA = "task446-runtime-source-inventory/1"

VALIDATION_MIN_SAMPLES = 6
VALIDATION_MAX_SAMPLES = 8


def canonical_sample_id(ordinal: int) -> str:
    if ordinal < 0 or ordinal > 999_999_999:
        raise ValueError("ordinal must fit the canonical nine-digit range")
    return f"{TASK_SLUG}_{ordinal:09d}"
