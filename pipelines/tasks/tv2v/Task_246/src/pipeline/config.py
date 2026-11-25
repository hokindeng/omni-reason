"""Canonical Task 246 configuration."""

TASK_ID = "Task_246"
TASK_NAME = "surface_material_property_visualization"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.3.2"
SOURCE_DATASET = "OpenSurfaces"
SOURCE_RELEASE_URI = "s3://labelmaterial/release/opensurfaces-release-0.zip"

FPS = 5.0
NUM_FRAMES = 10
MAX_DIMENSION = 1280
OVERLAY_ALPHA_START = 0.12
OVERLAY_ALPHA_END = 0.48
CONTOUR_THICKNESS = 3
MIN_MASK_PIXELS = 64
PANEL_FONT_SCALE_MIN = 1.0
PANEL_FONT_SCALE_MAX = 1.6
PANEL_FONT_REFERENCE_WIDTH = 800.0
CAMERA_ZOOM_END = 1.06
CAMERA_PAN_X_FRACTION = 0.012
CAMERA_PAN_Y_FRACTION = 0.008

PROMPT = (
    "Identify the target surface material region in Input, progressively highlight "
    "that surface in Target, and display its material name, substance, and available "
    "reflectance properties while preserving the rest of the scene."
)
