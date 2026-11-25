"""Frozen task constants."""

TASK_ID = "Task_639"
TASK_NAME = "first_frame_query_point_trajectory_visualization"
PIPELINE_VERSION = "1.0.0"
DATASET = "PointOdyssey v1.2"
WIDTH = 960
HEIGHT = 540
FPS = 24.0
WINDOW_FRAMES = 240
STRIDE_FRAMES = 120
TRAIL_FRAMES = 24
MIN_VISIBLE_FRACTION = 0.65
MIN_MOTION_PIXELS = 48.0
PROMPT = (
    "Track the surface point indicated by the ring in the first frame through the entire video. "
    "Return the same scene, framing, frame order, and timing with a small cyan marker and short "
    "trajectory trail at that point in every frame where it is visible; hide the marker while "
    "the point is occluded or outside the view, and restore the same point when it becomes visible again."
)
