"""Task-level constants for the Task 283 RV2V migration."""

from pathlib import Path

TASK_ID = "Task_283"
TASK_NAME = "robot_skeleton_action_visualization"
PIPELINE_VERSION = "1.0.0"
MIN_EXTRINSIC_IOU = 0.82

FPS = 15.0
FRAMES_PER_WINDOW = 60
WINDOW_STRIDE_FRAMES = 60

DEFAULT_ROSTER_PATH = (
    Path(__file__).resolve().parents[2] / "config" / "source_roster.v1.json"
)
DEFAULT_CACHE_ROOT = Path("/tmp/rv2v-task283/source-cache-v1.0.0")
DEFAULT_OUTPUT_ROOT = Path(
    "/tmp/rv2v-output/Task_283_robot_skeleton_action_visualization"
)
VALIDATION_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/validation/"
    "Task_283_robot_skeleton_action_visualization/runs"
)
FINAL_S3_URI = (
    "s3://__OMNI_RV2V_BUCKET__/final/taxonomy/"
    "Task_283_robot_skeleton_action_visualization"
)

PROMPT = (
    "Overlay the synchronized colored robot skeleton from the Reference video "
    "onto the corresponding frames of the Input video. Preserve the Input "
    "scene, motion, timing, and all pixels outside the Reference video's "
    "colored link lines and joint markers."
)

REFERENCE_PATH = "reference/robot_skeleton.mp4"
BACKGROUND_RGB = (255, 255, 255)

# Fixed task-level colours for the seven physical-center link segments. The
# paper does not publish exact styling values; these are explicit Task 283
# parameters and are visible to the model in every Reference frame.
LINK_RGB = (
    (249, 115, 22),
    (250, 204, 21),
    (34, 197, 94),
    (6, 182, 212),
    (59, 130, 246),
    (139, 92, 246),
    (236, 72, 153),
)
SKELETON_SEGMENT_INDICES = tuple(range(1, 8))
LINE_WIDTH_AT_720P = 7
JOINT_RADIUS_AT_720P = 6
OUTLINE_WIDTH_AT_720P = 2
MIN_VISIBLE_SEGMENTS_PER_FRAME = 3
MIN_VISIBLE_FRAME_FRACTION = 0.90
MIN_PROJECTED_LENGTH_PX_AT_720P = 80.0

JOINT_MIN_RAD = (-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973)
JOINT_MAX_RAD = (2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973)
JOINT_LIMIT_TOLERANCE_RAD = 1e-6
MAX_EEF_CLOSURE_ERROR_M = 1e-5
SOURCE_DISCOVERY_WORKERS = 8
