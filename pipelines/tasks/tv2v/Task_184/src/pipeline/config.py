"""Frozen Task_184 behavior and source constants."""

TASK_ID = "Task_184"
TASK_NAME = "slam_loop_closure_detection"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.1.0"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_184_slam_loop_closure_detection_data-pipeline/"
)
WIDTH = 640
HEIGHT = 480
FPS = 10
OUTPUT_FRAMES = 101
EVENT_OUTPUT_INDEX = 96
EVENT_OUTPUT_FRAMES = OUTPUT_FRAMES - EVENT_OUTPUT_INDEX
POSITIVE_COUNT = 500
NEGATIVE_COUNT = 500
MAX_POSITIVES_PER_CURRENT = 5
NEGATIVE_INTERVAL_LENGTHS = (150, 200, 250, 300, 400, 500)
MINIMUM_GAP_SECONDS = 10.0
MAXIMUM_POSITIVE_DISTANCE_METERS = 0.20
MAXIMUM_POSITIVE_ORIENTATION_DEGREES = 30.0
MINIMUM_CLEAR_NEGATIVE_DISTANCE_METERS = 2.00
APPEARANCE_METHOD = "task184-spatial-histogram-hog-layout-v1"
APPEARANCE_HISTOGRAM_WEIGHT = 0.35
APPEARANCE_HOG_WEIGHT = 0.45
APPEARANCE_LAYOUT_WEIGHT = 0.20
APPEARANCE_MAX_PAIR_SCORE = 0.90
APPEARANCE_MIN_RUN3_SCORE = 0.85
APPEARANCE_PAIRED_MAX_SCORE = 0.84
APPEARANCE_PAIRED_MIN_RUN5_SCORE = 0.80

TUM_ARCHIVES = (
    "rgbd_dataset_freiburg1_desk.tgz",
    "rgbd_dataset_freiburg1_room.tgz",
    "rgbd_dataset_freiburg2_large_with_loop.tgz",
    "rgbd_dataset_freiburg3_long_office_household.tgz",
    "rgbd_dataset_freiburg3_nostructure_notexture_near_withloop.tgz",
    "rgbd_dataset_freiburg3_nostructure_texture_near_withloop.tgz",
)

PROMPT = (
    "Detect loop closure in this single, chronological camera video. Keep the original footage, "
    "frame order, geometry, and timing unchanged. If the view near the end has recognizable "
    "visual overlap with a place shown earlier in the same video, add a green border and a LOOP "
    "CLOSURE banner, plus a top-right thumbnail copied from the matched earlier frame. If the "
    "view near the end has no visually overlapping earlier place, add a red border and a NO LOOP "
    "banner. Do not split the frame or introduce a second input video."
)
