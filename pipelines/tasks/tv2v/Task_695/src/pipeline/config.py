from __future__ import annotations

TASK_ID = "Task_695"
TASK_NAME = "gaze_conditioned_egocentric_interaction_continuation"
PIPELINE_VERSION = "0.1.0"
DATASET = "HD-EPIC"
FPS = 30
WIDTH = 1408
HEIGHT = 1408
FRAMES = 120
INPUT_CODEC = "libx264"
CRF = 18
PRESET = "medium"
PIX_FMT = "yuv420p"
GAZE_BGR = (255, 255, 0)
OUTLINE_BGR = (0, 0, 0)
RING_RADIUS = 18
OUTLINE_WIDTH = 7
RING_WIDTH = 4

PROMPTS = {
    "pickup": (
        "Continue the egocentric interaction. Use the gaze marker to determine "
        "which object the person will pick up."
    ),
    "placement": (
        "Continue the egocentric interaction. Use the gaze marker to determine "
        "where the held object will be placed."
    ),
}
