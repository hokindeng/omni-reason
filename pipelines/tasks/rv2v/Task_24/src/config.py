"""Frozen Task 24 identity and semantics."""

TASK_ID = "Task_24"
TASK_NAME = "reference_guided_bimanual_robot_exo_to_head_ego_translation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

RAW_BUCKET = "__OMNI_RV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation_data-pipeline"
)
RAW_URI = f"s3://{RAW_BUCKET}/{RAW_PREFIX}/"
SOURCE_INVENTORY_SHA256 = (
    "c4ab73bee5f9e94f6ec1013abbfa1bfd4fd090c6fe25cc0b3661a3c2bc03db5a"
)
SOURCE_REPOSITORY_COUNT = 112
SOURCE_OBJECT_COUNT = 46323
SOURCE_TOTAL_BYTES = 95674523539
EXPECTED_FULL_UNITS = 8951
SAMPLE_ID_DIGITS = 9

INPUT_VIEW = "observation.images.cam_front_rgb"
TARGET_VIEW = "observation.images.cam_head_rgb"
FPS = 30.0
WIDTH = 640
HEIGHT = 480
REFERENCE_PATH = "reference/reference_image1.png"
PROMPT = (
    "Using reference_image1 as the initial robot-head-camera view, translate "
    "the complete synchronized external-front-camera video into the "
    "robot-head-camera view of the same Airbot MMK2 episode. Preserve both "
    "arms and dexterous hands, object states, contact events, action order, "
    "scene geometry, and frame-level timing."
)

SELECTION_SCHEMA = "rv2v-task24-validation-selection/2"
FULL_SELECTION_SCHEMA = "rv2v-task24-full-selection/2"
GENERATION_RECEIPT_SCHEMA = "rv2v-task24-generation-receipt/1"
AUDIT_SCHEMA = "rv2v-task24-validation-audit/1"
FINAL_AUDIT_SCHEMA = "rv2v-task24-final-audit/1"
FINAL_URI = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_24_reference_guided_bimanual_robot_exo_to_head_ego_translation/"
)
