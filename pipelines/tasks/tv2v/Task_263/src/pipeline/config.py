"""Frozen Task_263 prompt-guided single-object grounding policy."""

from dataclasses import dataclass

TASK_ID = "Task_263"
TASK_NAME = "prompt_guided_single_object_3d_grounding"
PIPELINE_NAME = "task263-arkitscenes-prompt-guided-single-object-3d-grounding"
PIPELINE_VERSION = "1.2.0"
ELIGIBILITY_POLICY_VERSION = "1.2.0"

FPS = 10
SEGMENT_FRAME_LIMIT = 81
MIN_SEGMENT_FRAMES = 60
SEGMENT_SECONDS = SEGMENT_FRAME_LIMIT / FPS
SOURCE_MEDIAN_FRAME_INTERVAL_SECONDS = 0.10
SOURCE_MEDIAN_FRAME_INTERVAL_TOLERANCE_SECONDS = 0.01

BOX_COLOR_RGB = (255, 32, 32)
BOX_LINE_THICKNESS_PIXELS = 2
NEAR_PLANE_METERS = 0.05
DEPTH_ABSOLUTE_TOLERANCE_METERS = 0.15
DEPTH_RELATIVE_TOLERANCE = 0.05
MIN_VISIBLE_EDGE_RATIO = 0.10
MIN_VISIBLE_EDGE_SAMPLES = 20
MIN_VISIBLE_FRAMES = FPS
MIN_VISIBLE_FRAME_FRACTION = 0.30
MIN_MAXIMUM_VISIBLE_EDGE_RATIO = 0.25
MIN_RECOGNIZABLE_FRAMES = 10
MIN_RECOGNIZABLE_PROJECTED_IN_FRAME_RATIO = 0.70
MIN_RECOGNIZABLE_PROJECTED_AREA_FRACTION = 0.02
MIN_RECOGNIZABLE_DEPTH_SUPPORT_RATIO = 0.50
MAX_ANNOTATIONS_PER_CAPTURE = 100

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_145_indoor_3d_object_box_visualization_data-pipeline/"
)
MANIFEST_URI = RAW_PREFIX + "audit/selected_1000_manifest.json"


@dataclass(frozen=True)
class InventoryIdentity:
    source_manifest_sha256: str
    source_inventory_digest: str
    continuous_inventory_digest: str
    source_capture_count: int
    eligible_candidate_count: int


LEGACY_V1_1_1_INVENTORY_IDENTITY = InventoryIdentity(
    source_manifest_sha256=(
        "fdfc444bb35f0c7b6932e00f772f0b8909955965adab46dedeb60c95709fe4a1"
    ),
    source_inventory_digest=(
        "46f073524df652a7a44eae1b44c02ea97e5c27dddfd4f40a38480c43ef4f7378"
    ),
    continuous_inventory_digest=(
        "0c562155616f903fe50d5ce54c8063db41e41949940358df5cf6d0d3249d9515"
    ),
    source_capture_count=1000,
    eligible_candidate_count=4329,
)

# Exact PR #651 v1.2 census sealed from all 1,000 frozen captures. Generation accepts only this
# source census, its bound continuous namespace, and its complete row count.
OFFICIAL_INVENTORY_IDENTITY: InventoryIdentity | None = InventoryIdentity(
    source_manifest_sha256=(
        "fdfc444bb35f0c7b6932e00f772f0b8909955965adab46dedeb60c95709fe4a1"
    ),
    source_inventory_digest=(
        "4d56b6d985d72ebed458e4addc825ad0643088ce5246f2746c9f87d38e6a24c5"
    ),
    continuous_inventory_digest=(
        "6e8f1baec4a5816c5f7bc6ca6fe4e5d85a050f1bf8bc171bc638361875489b5e"
    ),
    source_capture_count=1000,
    eligible_candidate_count=1044,
)

LABEL_NAMES = {
    "tv_monitor": "television monitor",
    "refrigerator": "refrigerator",
    "stove": "stove",
    "bed": "bed",
    "toilet": "toilet",
    "bathtub": "bathtub",
    "fireplace": "fireplace",
}
