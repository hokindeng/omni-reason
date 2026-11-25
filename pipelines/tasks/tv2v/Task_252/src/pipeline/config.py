"""Frozen Task 252 behavior and source scope."""

from __future__ import annotations

TASK_ID = "Task_252"
TASK_NAME = "vehicle_motion_state_annotation"
TASK_MODALITY = "v2v"
PIPELINE_VERSION = "0.5.0"

PROMPT = (
    "Annotate the motion state of nearby visible vehicles in this driving video. "
    "In every frame, draw a bounding box around each vehicle whose projected "
    "bounding box covers more than 0.1% of the full image area, color the box red "
    "if the vehicle is stationary and green if it is moving, and display its "
    "current speed in km/h above the box. If eligible vehicle boxes overlap by at "
    "least 15% of the smaller box area, annotate only the nearer vehicle. Ignore "
    "smaller, distant, or materially overlapping farther vehicles. Do not annotate "
    "pedestrians, cyclists, or any non-vehicle object, and keep everything else in "
    "the video unchanged."
)
PROMPT_BYTES = (PROMPT + "\n").encode("utf-8")

DATASET_NAME = "Waymo Open Dataset Perception"
WAYMO_RELEASE = "1.4.3"
OFFICIAL_GCS_BUCKET = "waymo_open_dataset_v_1_4_3"
OFFICIAL_GCS_PREFIX = "individual_files"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_252_vehicle_motion_state_annotation_data-pipeline/"
)

# Complete public-GT Waymo Perception scope, in bytewise GCS object-name order,
# with training first and validation second. The 150 testing scenes are excluded
# because Waymo does not publish their ground truth.
SPLIT_SCOPE = (("training", 798), ("validation", 202))
EXPECTED_SOURCE_SCENES = sum(limit for _, limit in SPLIT_SCOPE)
EXPECTED_FILES_PER_SAMPLE = 4
EXPECTED_FINAL_OBJECTS = EXPECTED_SOURCE_SCENES * EXPECTED_FILES_PER_SAMPLE
EXCLUDED_SPLITS = ("testing",)

FRONT_CAMERA_ENUM = 1
FPS = 10.0
FRAME_INTERVAL_SECONDS = 0.1
STATIONARY_THRESHOLD_MPS = 0.5
SPEED_MEDIAN_WINDOW = 3
MIN_RENDERED_VEHICLE_BOX_AREA_RATIO = 0.001
PROJECTED_OVERLAP_SUPPRESSION_RATIO = 0.15

STATIONARY_RGB = (255, 0, 0)
MOVING_RGB = (0, 255, 0)
TEXT_RGB = (255, 255, 255)
TEXT_BACKGROUND_RGB = (0, 0, 0)
BOX_LINE_WIDTH_PX = 4
TEXT_FONT_FAMILY = "DejaVu Sans"
TEXT_FONT_STYLE = "Book"
TEXT_FONT_SHA256 = "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22"
TEXT_FONT_SIZE_PX = 48
TEXT_PADDING_PX = 6

VIDEO_CODEC = "libx264"
VIDEO_CRF = 0
VIDEO_PIXEL_FORMAT = "yuv420p"
VIDEO_PRESET = "medium"
VIDEO_THREADS = 1

TASK = {"id": TASK_ID, "name": TASK_NAME, "modality": TASK_MODALITY}
