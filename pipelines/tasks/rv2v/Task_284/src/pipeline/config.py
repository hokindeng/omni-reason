"""Task-level constants for Task 284."""

from pathlib import Path

TASK_ID = "Task_284"
TASK_NAME = "robot_EEF_action_visualization"
PIPELINE_VERSION = "1.0.2"

FPS = 15.0
FRAMES_PER_WINDOW = 60
WINDOW_STRIDE_FRAMES = 60

DEFAULT_ROSTER_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "source_roster.v1.json"
)
DEFAULT_CACHE_ROOT = Path("/tmp/rv2v-task284/source-cache-v1.0.0")
DEFAULT_OUTPUT_ROOT = Path(
    "/tmp/rv2v-output/Task_284_robot_EEF_action_visualization"
)
VALIDATION_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_284_robot_EEF_action_visualization/runs"
)
FINAL_S3_URI = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_284_robot_EEF_action_visualization"
)

PROMPT = (
    "Overlay the synchronized end-effector coordinate-frame visualization "
    "from the Reference video onto the corresponding frames of the Input "
    "video. Preserve the Input scene, motion, timing, and all pixels outside "
    "the Reference video's red, green, and blue coordinate axes and dark origin mark."
)

REFERENCE_PATH = "reference/eef_pose.mp4"

# Figure 2 in arXiv:2607.19343v1 establishes the white-background coordinate-
# frame representation but does not publish renderer constants. These explicit
# task parameters match the inspected paper figure and the retained Task 261
# prototype without claiming unpublished author values.
AXIS_LENGTH_M = 0.08
AXIS_RGB = ((255, 0, 0), (0, 180, 0), (0, 80, 255))
BACKGROUND_RGB = (255, 255, 255)
ORIGIN_RGB = (24, 24, 27)
LINE_WIDTH_AT_720P = 3
ORIGIN_RADIUS_AT_720P = 3

MIN_VISIBLE_AXES_PER_FRAME = 2
MIN_VISIBLE_FRAME_FRACTION = 0.90
MIN_PROJECTED_AXIS_LENGTH_PX_AT_720P = 8.0
