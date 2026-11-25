"""Frozen Task_364 parameters."""

from __future__ import annotations

from pathlib import Path


TASK_ID = "Task_364"
TASK_NAME = "aerial_vehicle_trajectory_overlay"
PIPELINE_NAME = "task364-uavdt-reference-guided-aerial-vehicle-trajectory-overlay"
PIPELINE_VERSION = "1.0.0"
DATASET = "UAVDT-Benchmark-M"
DEFAULT_GEOMETRY = (1024, 540)
SEQUENCE_GEOMETRY_OVERRIDES = {"M0901": (960, 540)}
FPS = 30
WINDOW_FRAMES = 81
WINDOW_STRIDE = 40
EXPECTED_CANDIDATE_COUNT = 984
EXPECTED_SPLIT_COUNTS = {"train": 579, "test": 405}
GATE_B_INDICES = (0, 78, 92, 149, 240, 296, 551, 746)
TRAIL_PREVIOUS_FRAMES = 30
REFERENCE_FILENAME = "query_markers.mp4"
QUERY_MARKER_RADIUS = 12
FRAME_ARCHIVE = "UAV-benchmark-M.zip"
ANNOTATION_ARCHIVE = "UAV-benchmark-MOTD_v1.0.zip"
ATTRIBUTE_ARCHIVE = "M_attr.zip"
FRAME_MEMBER_ROOT = "UAV-benchmark-M"
ANNOTATION_MEMBER_ROOT = "UAV-benchmark-MOTD_v1.0/GT"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_364_aerial_vehicle_trajectory_overlay_data-pipeline/"
)
VALIDATION_PREFIX_TEMPLATE = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_364_aerial_vehicle_trajectory_overlay/runs/{generation_run_id}/gate-b/"
)
FINAL_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_364_aerial_vehicle_trajectory_overlay/"
)
PROMPT = (
    "Use reference/query_markers.mp4 to identify exactly which vehicles to track. "
    "Each colored ring appears once, at the first annotated appearance of one target "
    "vehicle. In the Target, keep the Input video unchanged and draw a matching-color "
    "bounding box around each marked vehicle on every frame where it is observed, "
    "together with a fading center-point trail using the current frame and up to the "
    "previous 30 consecutively observed frames. Do not annotate unmarked vehicles, "
    "do not connect a trail across a missing observation, and do not add IDs, class "
    "names, legends, or future positions."
)
CATEGORY_NAMES = {1: "car", 2: "truck", 3: "bus"}
OUT_NAMES = {1: "none", 2: "medium", 3: "small"}
OCCLUSION_NAMES = {1: "none", 2: "large", 3: "medium", 4: "small"}
ATTRIBUTE_NAMES = (
    "daylight",
    "night",
    "fog",
    "low_altitude",
    "medium_altitude",
    "high_altitude",
    "front_view",
    "side_view",
    "bird_view",
    "long_term",
)


def config_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "config"
