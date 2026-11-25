"""Frozen Task 377 task contract."""

TASK_ID = "Task_377"
TASK_NAME = "visible_dual_gripper_openness_state_overlay"
PIPELINE_NAME = "task377_visible_dual_gripper_openness_state_overlay"
PIPELINE_VERSION = "0.2.0"
DATASET = "simple-world-lab/HiFi-UMI-2K"
DATASET_REVISION = "a53b7b5784afdd50b2fda9195c9f724ef75ffdaf"
VIEW = "observation.images.head_main"
FPS = 25.0
INPUT_WIDTH = 640
INPUT_HEIGHT = 512
FOOTER_HEIGHT = 96
TARGET_WIDTH = 640
TARGET_HEIGHT = INPUT_HEIGHT + FOOTER_HEIGHT
RIGHT_STATE_INDEX = 9
LEFT_STATE_INDEX = 19
TRACE_MIN_RAD = -0.1
TRACE_MAX_RAD = 0.9
NEAR_STATIC_RANGE_RAD = 0.005
# Display bounds, not anatomical joint limits; reject out-of-range values.
PROMPT = (
    "For every frame of this complete natural manipulation episode, preserve the native head-view "
    "scene and add a synchronized footer showing the current right and left gripper opening "
    "angles in radians. Display each raw angle numerically and plot its complete-episode trace "
    "with the current frame marked. Use the same fixed -0.100 to +0.900 rad display scale for "
    "both grippers and every episode; never auto-zoom small changes. Mark traces spanning at most "
    "0.005 rad as NEAR STATIC. Use current observed state only. Do not infer an openness "
    "percentage, open/closed class, command, future action, or next-state target."
)
