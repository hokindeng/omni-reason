"""Frozen Task 349 source identity and media contract."""

from __future__ import annotations

from dataclasses import dataclass


TASK_ID = "Task_349"
TASK_NAME = "instruction_guided_region_preserving_video_editing"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"

DATASET = "HiDream-ai/ReCo-Data"
SOURCE_REVISION = "63c6481a4aedae39ec602ce8e17a836cc07b4ca9"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = (
    "raw/taxonomy/Task_151_instruction_guided_video_object_addition/"
    "ReCo-Data/"
)
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"
EXPECTED_RAW_OBJECTS = 600
EXPECTED_RAW_BYTES = 1_378_033_752_983

EXPECTED_WIDTH = 832
EXPECTED_HEIGHT = 480
EXPECTED_FPS = 16.0
EXPECTED_FRAMES = 81
VALIDATION_SAMPLES = 8


@dataclass(frozen=True)
class FamilyContract:
    name: str
    config_rows: int
    source_archives: int
    target_archives: int
    eligible_samples: int
    eligible_unique_pairs: int
    eligible_source_groups: int
    excluded_rows: int
    excluded_indices_sha256: str

    @property
    def config_key(self) -> str:
        return f"{RAW_PREFIX}{self.name}/{self.name}_data_configs.json"

    @property
    def source_archive_prefix(self) -> str:
        return f"{RAW_PREFIX}{self.name}/src_videos/"

    @property
    def target_archive_prefix(self) -> str:
        return f"{RAW_PREFIX}{self.name}/tar_videos/"


FAMILIES = (
    FamilyContract(
        "add",
        115_652,
        58,
        58,
        115_652,
        115_650,
        115_650,
        0,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
    FamilyContract(
        "remove",
        121_672,
        61,
        61,
        121_648,
        121_647,
        121_647,
        24,
        "d735f0fde62df8fb486f661d9e535842419cff2c1ec0f1ac0e13f6e4e6f79286",
    ),
    FamilyContract(
        "replace",
        156_678,
        79,
        79,
        156_677,
        156_673,
        156_673,
        1,
        "a32c494eb4cd06cfbe4c80086838e72372d583d54078683c20b900114d4a98ce",
    ),
    FamilyContract(
        "style",
        130_657,
        88,
        88,
        130_657,
        130_657,
        13_070,
        0,
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    ),
)
FAMILY_BY_NAME = {item.name: item for item in FAMILIES}
EXPECTED_CONFIG_ROWS = sum(item.config_rows for item in FAMILIES)
EXPECTED_ELIGIBLE_SAMPLES = sum(item.eligible_samples for item in FAMILIES)
