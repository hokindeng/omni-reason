"""Frozen Task_331 source, semantic, and renderer configuration."""

from .visuals import (
    MIN_ROLE_PIXELS,
    MIN_VISIBLE_FRAME_FRACTION,
    ROLE_COLORS_HEX,
)


TASK_ID = "Task_331"
TASK_NAME = "robot_tool_target_semantic_role_highlighting"
PIPELINE_VERSION = "0.2.3"

DATASET = "NVIDIA Video to Data: Robot Dexterity Task Library and Dataset"
SOURCE_SPLIT = "pinned-revision-2376c2eb4776"
SOURCE_REVISION = "2376c2eb477685ac5da47d3b634fbed31c0ccef5"
SOURCE_INVENTORY_SHA256 = (
    "b864ef835946eb68b409b0f59e29d289d46ba93351f80babcc69f9d1792ac613"
)
RAW_AUDIT_SHA256 = "5e0c9cf408804c0052e49f85ee2fb3f9d4b267adfde7952f211f652b2c668adb"
TACO_ASSET_AUDIT_SHA256 = (
    "c444a8a812577c2d508a0dd95bd5e2dfe615dbced1775e5a6a5965d9e391cecc"
)
SOURCE_BUCKET = "__OMNI_TV2V_BUCKET__"
SOURCE_RAW_TASK_ID = "Task_328"
SOURCE_RAW_TASK_NAME = "robot_object_contact_slip_correction"
SOURCE_RAW_PREFIX = (
    "raw/taxonomy/"
    f"{SOURCE_RAW_TASK_ID}_{SOURCE_RAW_TASK_NAME}_data-pipeline/"
    f"upstream/{SOURCE_REVISION}/"
)
SOURCE_RAW_URI = f"s3://{SOURCE_BUCKET}/{SOURCE_RAW_PREFIX}"
SOURCE_ASSET_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_328_robot_object_contact_slip_correction_data-pipeline/"
    "supporting_sources/taco-v1-object-models/sha256/"
    "7b5209c7e856246cf20b379a599d756d18e8bbbbf7820bf9fe48a334f9a06cfe/"
    "Object_Models.zip"
)

CANDIDATE_INVENTORY_SCHEMA = "tv2v-task328-motion-contact-census/1"
CANDIDATE_INVENTORY_TASK_ID = "Task_328"
CANDIDATE_INVENTORY_SHA256 = (
    "c2c73a7a0011a8b35e9ed4fd64e04e364eb7b1429714a4477e55818501f68544"
)
PHYSICAL_MOTION_COUNT = 1_575
LOGICAL_MOTION_COUNT = 1_215
DUPLICATE_MOTION_COUNT = 360
SOURCE_CONTACT_ELIGIBLE_COUNT = 1_148
SOURCE_CONTACT_INELIGIBLE_COUNT = 67

RENDER_REPORT_SCHEMA = "task331-semantic-role-render/2"
GENERATION_AUDIT_SCHEMA = "task331-generation-audit/1"

RENDERER_SHA256 = "d4263d74f19a29a71efbc50323878ca50e0abf38d59e170b9e3e830799eb61da"
RENDERER_SEED = 0
APP_RENDERER = "RaytracedLighting"
RENDERER_MODE = "semantic_segmentation"
SEGMENTATION_ANNOTATOR = "semantic_segmentation"
SEGMENTATION_COLORIZE = False
SEMANTIC_LABEL_TYPE = "class"
SCENE_PALETTE = {
    "background": "#181818",
    "unlabelled": "#8A8A8A",
    "robot": "#B8B8B8",
    "ground": "#2B2B2B",
}
WIDTH = 640
HEIGHT = 480

PROMPT = (
    "Highlight the manipulated tool in orange and the interaction target in blue. "
    "Preserve the robot motion, object poses, camera, scene, timing, and all other content."
)

SEMANTIC_CONTRACT = {
    "input": {
        "tool": ROLE_COLORS_HEX["neutral"],
        "target": ROLE_COLORS_HEX["neutral"],
    },
    "target": {
        "tool": ROLE_COLORS_HEX["tool"],
        "target": ROLE_COLORS_HEX["target"],
    },
    "minimum_role_pixels": MIN_ROLE_PIXELS,
    "minimum_visible_frame_fraction": MIN_VISIBLE_FRAME_FRACTION,
}
