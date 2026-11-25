"""Task 471 MovingCables pipeline configuration."""

from __future__ import annotations


TASK_ID = "Task_471"
TASK_NAME = "moving_cable_motion_segmentation"
PIPELINE_NAME = "task471-moving-cable-motion-segmentation"
PIPELINE_VERSION = "0.1.0"

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_471_moving_cable_motion_segmentation_data-pipeline/archives"
)
DEFAULT_SOURCE_PACKAGE = "MovingCables_sample.tar"
DEFAULT_SOURCE_URI = f"{RAW_PREFIX}/{DEFAULT_SOURCE_PACKAGE}"

PROMPT_TEMPLATE = (
    "Highlight only the moving cable or hose pixels in this video using a "
    "translucent {overlay_color_name} mask color (RGB {overlay_color_rgb}) "
    "while preserving the original scene, timing, and background."
)

OVERLAY_COLOR_RGB = [255, 0, 160]
OVERLAY_CANDIDATE_COLORS_RGB = [
    [0, 255, 255],
    [255, 255, 0],
    [0, 255, 0],
    [0, 80, 255],
    [255, 0, 160],
    [255, 255, 255],
]
OVERLAY_COLOR_NAMES = {
    (0, 255, 255): "cyan",
    (255, 255, 0): "yellow",
    (0, 255, 0): "green",
    (0, 80, 255): "blue",
    (255, 0, 160): "magenta",
    (255, 255, 255): "white",
}
OVERLAY_ALPHA = 0.55
