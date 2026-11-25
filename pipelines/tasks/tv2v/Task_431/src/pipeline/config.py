"""Frozen task, rendering, and encoding constants for Task 431."""

TASK_ID = "Task_431"
TASK_NAME = "egocentric_gaze_scanpath_state_reconstruction"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.8.0"

DATASET_NAME = "EGTEA Gaze+"
EXPECTED_SESSIONS = 86
SOURCE_VIDEO_FPS = 24
SOURCE_VIDEO_WIDTH = 640
SOURCE_VIDEO_HEIGHT = 480
SOURCE_GAZE_WIDTH = 1280
SOURCE_GAZE_HEIGHT = 960

WINDOW_FRAMES = 81
WINDOW_STRIDE = 81
MINIMUM_VALID_GAZE_FRAMES = 65
# The retained census is a coordinate-only upper bound. Production applies
# this stricter window-level QC without rewriting source rows or census IDs.
# 80 px is an engineering discontinuity screen at 640x480, not a biological
# saccade threshold or a claim that faster measured movements are impossible.
MAXIMUM_ADJACENT_GAZE_STEP_PX = 80.0
TRAIL_FRAMES = 12
# Same conservative per-window rule used for the eight real previews.
# A wholly dark RGB frame may be publisher privacy masking; do not restore it.
MINIMUM_NONBLANK_FRAME_MAX = 16

# Frozen Gate B rendering and encoding contract.  Coordinates are first
# averaged on the 1280x960 gaze plane and then mapped to the 640x480 video
# plane with floor scaling.  The renderer is deliberately dependency-light:
# every primitive is rasterized with NumPy so the Target does not depend on a
# platform drawing library.
# Color is an output-format constant, never a gaze-state or confidence label.
GAZE_COLOR_RGB = (0, 255, 255)
# Reject injected answer-like structures in Input, including the old palette.
INPUT_FORBIDDEN_PALETTE_RGB = (GAZE_COLOR_RGB, (255, 165, 0), (160, 160, 160))
CURRENT_POINT_RADIUS_PX = 7
TRAIL_POINT_RADIUS_PX = 3
TRAIL_LINE_RADIUS_PX = 1
TRAIL_ALPHA_DENOMINATOR = TRAIL_FRAMES + 1

VIDEO_CODEC = "h264"
VIDEO_ENCODER = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
VIDEO_CRF = 10
VIDEO_PRESET = "medium"
VIDEO_THREADS = 1

# Decoded-frame validation tolerances for the frozen lossy H.264 encoding.
# The Target additionally receives support-aware checks in generation.py.
MAX_DECODED_FRAME_MAE = 8.0
MAX_TARGET_ACTIVE_MAE = 35.0
MAX_TARGET_FRAME_ACTIVE_MAE = 55.0
MAX_TARGET_CURRENT_MARKER_MAE = 55.0
MIN_TARGET_FRAME_ENERGY_RATIO = 0.55
MAX_TARGET_FRAME_ENERGY_RATIO = 1.60
MAX_TARGET_BACKGROUND_ERROR = 32
TARGET_SUPPORT_MARGIN_PX = 4
INPUT_ALIGNMENT_SAMPLE_STRIDE = 8
MIN_INPUT_MISALIGNMENT_ADVANTAGE = 0.75
INPUT_LOCAL_TILE_SIZE = 32
MAX_INPUT_LOCAL_TILE_MAE = 4.0
# RGB-overlay Target tiles exclude a four-pixel drawing margin. The saturated
# overlay changes H.264 prediction/chroma errors compared with plain Input.
# Bound unchanged-scene tiles by the existing full-frame RGB error ceiling;
# never relax marker center/color checks or Input's stricter 4.0 ceiling.
MAX_OVERLAY_BACKGROUND_TILE_MAE = 8.0
INPUT_FORBIDDEN_COLOR_TOLERANCE = 56
INPUT_FORBIDDEN_SOURCE_DISTANCE = 72
INPUT_FORBIDDEN_CHANGE_MAE = 24
MIN_INPUT_FORBIDDEN_COLOR_PIXELS = 16
MIN_INPUT_FORBIDDEN_COLOR_SPAN = 5
TARGET_CURRENT_SEARCH_RADIUS_PX = 2
MAX_TARGET_EXTRACTED_COLOR_MAE = 40.0

PROMPT = (
    "Reconstruct the camera wearer's measured gaze scanpath from this "
    "egocentric video. Return the same video with the current gaze point and "
    "its 12-frame fading trail overlaid directly on each corresponding RGB "
    "frame. Preserve the scene, frame order, duration, and camera motion. "
    "Use the same cyan color for every gaze point and connecting segment; "
    "fade older trail elements by reducing opacity, not by changing color. "
    "Do not encode gaze type or confidence using color. "
    "Do not replace the scene with a black background, render a "
    "saliency heatmap, or add text or legends."
)

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_431_egocentric_gaze_scanpath_state_reconstruction_data-pipeline/"
)
