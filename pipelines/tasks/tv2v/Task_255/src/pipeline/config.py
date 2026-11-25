"""Frozen Task 255 constants."""

TASK_ID = "Task_255"
TASK_NAME = "vehicle_motion_state_annotation"
MODALITY = "v2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.5.1"

NUSCENES_VERSION = "v1.0-trainval"
NUSCENES_DEVKIT_VERSION = "1.2.0"
CAMERA_CHANNEL = "CAM_FRONT"
EXPECTED_SCENES = 850
EXPECTED_TRAIN_SCENES = 700
EXPECTED_VAL_SCENES = 150
EXPECTED_SELECTED_FRAMES = 165_349

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_255_vehicle_motion_state_annotation_data-pipeline/"
    "official/v1.0-trainval/"
)
RAW_ARCHIVE_BYTES = 177_749_788_346
RAW_ARCHIVE_COUNT = 11

FPS = 10
FRAME_PERIOD_US = 100_000
STOPPED_THRESHOLD_MPS = 0.5
NEAR_PLANE_METERS = 0.1
MAX_RENDER_DISTANCE_METERS = 40.0
PROJECTED_OVERLAP_SUPPRESSION_RATIO = 0.15

# RGB appearance. Labels use white text on an opaque black rectangle.
WIREFRAME_RGB = (0, 220, 255)
WIREFRAME_WIDTH = 3
LABEL_TEXT_RGB = (255, 255, 255)
LABEL_BACKGROUND_RGB = (0, 0, 0)
LABEL_BORDER_RGB = WIREFRAME_RGB
LABEL_PADDING = 4
LABEL_TEXT_GAP = 6
SPEED_FONT_SCALE = 0.58
SPEED_FONT_THICKNESS = 1
STATE_FONT_SCALE = 0.78
STATE_FONT_THICKNESS = 2

VIDEO_CODEC = "libx264"
VIDEO_CRF = 0
VIDEO_INPUT_PIXEL_FORMAT = "rgb24"
VIDEO_OUTPUT_PIXEL_FORMAT = "yuv420p"
VIDEO_COLOR_SPACE = "bt709"
VIDEO_COLOR_RANGE = "tv"
# RGB-to-4:2:0 conversion and browser RGB reconstruction can touch neighboring
# chroma samples. The decoded Input/Target identity audit expands only the
# pre-encode overlay mask by this deterministic, symmetric footprint.
VIDEO_CHROMA_GUARD_PIXELS = 4

PROMPT = (
    "Estimate the motion of every annotated vehicle in the driving video. In every frame, "
    "draw its 3D bounding box, show its current speed in km/h, and label its motion state as "
    "STOPPED or MOVING. Update the values as the motion changes, remove the overlay when the "
    "vehicle leaves the view, and keep everything else in the video unchanged."
)

VEHICLE_CATEGORY_PREFIX = "vehicle."


def canonical_sample_id(scene_ordinal: int) -> str:
    """Return the repository-standard Task 255 ID for one candidate scene."""
    if (
        isinstance(scene_ordinal, bool)
        or not isinstance(scene_ordinal, int)
        or not 0 <= scene_ordinal < EXPECTED_SCENES
    ):
        raise ValueError("scene ordinal must be an integer in the frozen candidate range")
    return f"{TASK_ID}_{TASK_NAME}_{scene_ordinal:09d}"
