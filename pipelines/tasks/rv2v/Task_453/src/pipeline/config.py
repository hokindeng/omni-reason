"""Frozen Task 453 source identity and task contract."""

from __future__ import annotations

TASK_ID = "Task_453"
TASK_NAME = "lewm_pusht_goal_conditioned_video_rollout"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.1"

DATASET = "quentinll/lewm-pusht"
SOURCE_REVISION = "655cd446b9929369d7d406001da85c15d1457850"
SOURCE_LICENSE = "MIT"
BUCKET = "__OMNI_TV2V_BUCKET__"
OUTPUT_BUCKET = "__OMNI_RV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = f"raw/taxonomy/{TASK_SLUG}_data-pipeline/"
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"
SOURCE_PAYLOAD_KEY = (
    f"{RAW_PREFIX}upstream/huggingface/quentinll/lewm-pusht/revisions/"
    f"{SOURCE_REVISION}/pusht_expert_train.h5.zst"
)
SOURCE_PAYLOAD_URI = f"s3://{BUCKET}/{SOURCE_PAYLOAD_KEY}"
SOURCE_PAYLOAD_VERSION_ID = "hnoyfVBZ5ownynt.5MRtXixj.Ta5RQrD"
SOURCE_PAYLOAD_BYTES = 13_136_247_974
SOURCE_PAYLOAD_SHA256 = (
    "7cfbd6d90fa2f27876379a5ff169715a36ed82edbda64f9e5b5bfa34d212f318"
)
SOURCE_HDF5_BYTES = 46_300_921_856
RAW_MANIFEST_VERSION_ID = "BAuI91t0xq95Rp.KrP9Y9vwSqpjcsD.o"
RAW_MANIFEST_SHA256 = (
    "024dcd88f8986d1eaade973a8900632407ab6ecd3dd8fd08e350557c10835e5a"
)

SOURCE_INVENTORY_SCHEMA = "task453-lewm-pusht-source-inventory/1"
CANDIDATE_INVENTORY_SCHEMA = "task453-lewm-pusht-candidate-inventory/1"
SELECTION_POLICY = (
    "per-episode-max-block-pose-change-min-score-5-earliest-tie/2"
)
PROMPT_POLICY = "achieved-final-state-reference-continuation/1"

FPS = 10
HISTORY_FRAMES = 16
FUTURE_FRAMES = 25
SOURCE_HEIGHT = 224
SOURCE_WIDTH = 224
INPUT_HEIGHT = SOURCE_HEIGHT
INPUT_WIDTH = SOURCE_WIDTH
TARGET_HEIGHT = SOURCE_HEIGHT
TARGET_WIDTH = SOURCE_WIDTH
BLOCK_ANGLE_RADIUS_PIXELS = 30.0
MIN_BLOCK_POSE_CHANGE_SCORE = 5.0

EXPECTED_EPISODES = 18_685
EXPECTED_STEPS = 2_336_736
EXPECTED_DATASETS = {
    "action": ([EXPECTED_STEPS, 2], "float32"),
    "ep_len": ([EXPECTED_EPISODES], "int32"),
    "ep_offset": ([EXPECTED_EPISODES], "int64"),
    "episode_idx": ([EXPECTED_STEPS], "int64"),
    "pixels": ([EXPECTED_STEPS, SOURCE_HEIGHT, SOURCE_WIDTH, 3], "uint8"),
    "proprio": ([EXPECTED_STEPS, 4], "float32"),
    "state": ([EXPECTED_STEPS, 7], "float32"),
    "step_idx": ([EXPECTED_STEPS], "int64"),
}

PROMPT = (
    "Continue the PushT manipulation shown in the Input toward the achieved final "
    "state shown in the Reference image. Return only the future scene, ending at "
    "that referenced state."
)

CORE_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
REFERENCE_PATH = "reference/final_state.png"
ROOT_ENTRIES = (*CORE_FILES, "reference")
PAYLOAD_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    REFERENCE_PATH,
    "metadata.json",
)
