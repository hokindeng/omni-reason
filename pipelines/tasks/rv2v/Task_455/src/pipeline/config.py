"""Frozen Task 455 constants."""

from __future__ import annotations


TASK_ID = "Task_455"
TASK_NAME = "ogbench_cube_goal_conditioned_manipulation_rollout"
PIPELINE_NAME = f"{TASK_NAME}_data_pipeline"
PIPELINE_VERSION = "1.0.0"

DATASET_NAME = "LeWM OGBench Cube single expert"
SOURCE_SPLIT = "all"
UPSTREAM_REPOSITORY = "quentinll/lewm-cube"
UPSTREAM_REVISION = "02a19a67a0dc8c9d6215f89c19e0a597691e152a"

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_KEY = (
    "raw/taxonomy/"
    "Task_455_ogbench_cube_goal_conditioned_manipulation_rollout_data-pipeline/"
    "cube_single_expert.tar.zst"
)
RAW_S3_URI = f"s3://{RAW_BUCKET}/{RAW_KEY}"
RAW_VERSION_ID = "po0EKtU.i2o4KxF9lQ.lPqwOULNMSh3r"
RAW_ARCHIVE_BYTES = 46_184_624_478
RAW_ARCHIVE_SHA256 = "3725d6a01abd492164441ef0a27e588f52b94a118fab56b96987b1a34a6c2600"
RAW_ARCHIVE_ETAG = "7f611d293c9419a46095a15cabd3f0c0-689"
RAW_MEMBER = "cube_single_expert.h5"
RAW_MEMBER_BYTES = 101_942_558_720
RAW_MEMBER_SHA256 = "0664d507c4ff12009010644c9ae950836f954e700c172ccf22e7423af1a55625"
RAW_SOURCE_MANIFEST_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_455_ogbench_cube_goal_conditioned_manipulation_rollout_data-pipeline/"
    "SOURCE_MANIFEST.json"
)
RAW_SOURCE_MANIFEST_VERSION_ID = "fSOE188mep1eg8CrG.vUTHBX7Sq7Juh3"
RAW_SOURCE_MANIFEST_BYTES = 1_666
RAW_SOURCE_MANIFEST_SHA256 = (
    "baadb54f3b8103f4d573819a7fc068047eb4f37c70cc26ef12c95e7868fd97d8"
)

SOURCE_FPS = 20
INPUT_HISTORY_FRAMES = 40
MIN_TARGET_FRAMES = 20
STABILITY_FRAMES = 5
MIN_TRANSLATION_METRES = 0.04
MIN_YAW_RADIANS = 0.35
MAX_STABLE_TRANSLATION_METRES = 0.006
MAX_STABLE_YAW_RADIANS = 0.12
GOAL_POSITION_SETTLING_TOLERANCE_METRES = 0.015
MAX_GOAL_POSITION_SETTLED_LEAD_FRAMES = 10
LARGE_TRANSLATION_METRES = 0.30
LARGE_YAW_RADIANS = 0.80
LONG_TARGET_FRAMES = 80

PROMPT = (
    "Continue the robot manipulation shown in the input video so that the cube "
    "reaches the goal configuration shown in the reference image."
)

REFERENCE_PATH = "reference/final_state.png"

PIXELS_PATH_CANDIDATES = (
    "pixels",
    "observation/pixels",
    "observations/pixels",
)
CUBE_POSITION_PATH_CANDIDATES = (
    "privileged_block_0_pos",
    "privileged/block_0_pos",
    "info/privileged/block_0_pos",
    "observation/privileged/block_0_pos",
)
CUBE_YAW_PATH_CANDIDATES = (
    "privileged_block_0_yaw",
    "privileged/block_0_yaw",
    "info/privileged/block_0_yaw",
    "observation/privileged/block_0_yaw",
)
CUBE_QUATERNION_PATH_CANDIDATES = (
    "privileged_block_0_quat",
    "privileged/block_0_quat",
    "info/privileged/block_0_quat",
    "observation/privileged/block_0_quat",
)
SUCCESS_PATH = "success"
EPISODE_INDEX_PATH = "ep_idx"
STEP_INDEX_PATH = "step_idx"
EPISODE_ID_PATH = "id"
TARGET_BLOCK_PATH = "privileged_target_block"
TARGET_POSITION_PATH = "privileged_target_block_pos"
TARGET_YAW_PATH = "privileged_target_block_yaw"

CANONICAL_ROOT_ENTRIES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", "reference"}
)
