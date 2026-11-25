"""Frozen Task 470 source identity and task contract."""

from __future__ import annotations

TASK_ID = "Task_470"
TASK_NAME = "pldm_tworooms_goal_conditioned_rollout"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

DATASET = "quentinll/lewm-tworooms"
SOURCE_REVISION = "6903a2de048b13819d812da0b4dd661290bc01e4"
SOURCE_LICENSE = "MIT"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
RAW_PREFIX = f"raw/taxonomy/{TASK_SLUG}_data-pipeline/"
RAW_S3_URI = f"s3://{BUCKET}/{RAW_PREFIX}"
SOURCE_PAYLOAD_KEY = (
    f"{RAW_PREFIX}upstream/huggingface/quentinll/lewm-tworooms/revisions/"
    f"{SOURCE_REVISION}/tworoom.tar.zst"
)
SOURCE_PAYLOAD_URI = f"s3://{BUCKET}/{SOURCE_PAYLOAD_KEY}"
SOURCE_PAYLOAD_VERSION_ID = "ecEXu4BKcjvAs_I4YoZWmjw7_hX5Oyi8"
SOURCE_PAYLOAD_BYTES = 3_425_937_909
SOURCE_PAYLOAD_SHA256 = (
    "494b1a02f0765cd9a0d9daf1786c419ced1009977fc45d01e3158932f8d080ca"
)
SOURCE_HDF5_BYTES = 12_775_849_984
SOURCE_HDF5_SHA256 = "129a36aa93ea0de488d2bcc876e396de9e3907bf66c6aae6394e542ef6a6d623"
RAW_MANIFEST_VERSION_ID = "FoBGqVrE2MZD6Bnhfnba6HecGcz9P.g7"
RAW_MANIFEST_SHA256 = "4f92e11a03d29f493a4457b6e0aff1c4f4279087300f3ab595234efa4b33df9c"

SOURCE_INVENTORY_SCHEMA = "task470-lewm-tworooms-source-inventory/1"
CANDIDATE_INVENTORY_SCHEMA = (
    "task470-lewm-tworooms-rv2v-unique-route-candidate-inventory/2"
)
SELECTION_POLICY = "source-terminal-goal-to-canonical-door-center-shortest-route/2"
GATE_B_SELECTION_SCHEMA = "task470-rv2v-unique-route-gate-b-selection/2"
GATE_B_SELECTION_POLICY = "eight-deterministic-source-risk-strata/2"
PROMPT_POLICY = "reference-goal-canonical-shortest-route-continuation/2"
ROUTE_POLICY = "door-center-two-leg-shortest-polyline/1"
RENDERER_POLICY = "stable-worldmodel-tworoom-fixed-numpy/1"

FPS = 10
HISTORY_FRAMES = 16
MAX_SOURCE_FUTURE_FRAMES = 80
MAX_TARGET_FRAMES = 80
SOURCE_HEIGHT = 224
SOURCE_WIDTH = 224
INPUT_HEIGHT = SOURCE_HEIGHT
INPUT_WIDTH = SOURCE_WIDTH
TARGET_HEIGHT = SOURCE_HEIGHT
TARGET_WIDTH = SOURCE_WIDTH

WALL_AXIS = "vertical"
WALL_CENTER_X = 112.0
WALL_THICKNESS = 10
DOOR_CENTER_Y = 49.0
DOOR_HALF_EXTENT = 14.0
COLLISION_DOOR_MARGIN = 1.75
DOOR_MIN_Y = DOOR_CENTER_Y - DOOR_HALF_EXTENT - COLLISION_DOOR_MARGIN
DOOR_MAX_Y = DOOR_CENTER_Y + DOOR_HALF_EXTENT + COLLISION_DOOR_MARGIN
SUCCESS_DISTANCE_EXCLUSIVE = 16.0
CANONICAL_ROUTE_SPEED = 5.0
BORDER_SIZE = 14
BORDER_THICKNESS = 4
AGENT_RADIUS = 7.0
AGENT_COLOR = (255, 0, 0)
WALL_COLOR = (0, 0, 0)
BACKGROUND_COLOR = (255, 255, 255)

EXPECTED_EPISODES = 10_000
EXPECTED_STEPS = 920_809
EXPECTED_CANDIDATES = 3_707
EXPECTED_EXCLUSIONS = EXPECTED_EPISODES - EXPECTED_CANDIDATES
EXPECTED_DATASETS = {
    "action": ([EXPECTED_STEPS, 2], "float32"),
    "distance_to_target": ([EXPECTED_STEPS], "float64"),
    "ep_idx": ([EXPECTED_STEPS], "int32"),
    "ep_len": ([EXPECTED_EPISODES], "int32"),
    "ep_offset": ([EXPECTED_EPISODES], "int64"),
    "id": ([EXPECTED_STEPS], "int64"),
    "observation": ([EXPECTED_STEPS, 10], "float64"),
    "pixels": ([EXPECTED_STEPS, SOURCE_HEIGHT, SOURCE_WIDTH, 3], "uint8"),
    "pos_agent": ([EXPECTED_STEPS, 2], "float32"),
    "pos_target": ([EXPECTED_STEPS, 2], "float32"),
    "proprio": ([EXPECTED_STEPS, 2], "float32"),
    "render_time": ([EXPECTED_STEPS], "float64"),
    "reward": ([EXPECTED_STEPS], "float64"),
    "step_idx": ([EXPECTED_STEPS], "int64"),
    "terminated": ([EXPECTED_STEPS], "bool"),
    "truncated": ([EXPECTED_STEPS], "bool"),
}

PROMPT = (
    "Continue the Two-Rooms navigation from the history video using the single "
    "canonical shortest route: move in a straight line to the exact center of "
    "the doorway, then in a straight line to the achieved goal state shown in "
    "the reference image, at constant speed. Return only that future scene and "
    "end exactly at the referenced goal state."
)

CORE_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)
REFERENCE_DIRECTORY = "reference"
REFERENCE_FILENAME = "goal_state.png"
REFERENCE_PATH = f"{REFERENCE_DIRECTORY}/{REFERENCE_FILENAME}"
