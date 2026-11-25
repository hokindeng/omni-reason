"""Frozen source and output contract for Task_334."""

TASK_ID = "Task_334"
TASK_NAME = "prompt_guided_single_view_multishot_recinematography"
TASK_NAME_ZH = "提示词引导的单视角多镜头分镜重拍"
PIPELINE_VERSION = "0.4.0"

SOURCE_DATASET = "KlingTeam/MultiCamVideo-Dataset"
SOURCE_REVISION = "4e7d995480cfa915f7c3721e616ed14789d87ff7"
SOURCE_LICENSE = "Apache-2.0"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_334_prompt_guided_single_view_multishot_recinematography_data-pipeline/"
)

DATASET_DIRECTORY = "MultiCamVideo-Dataset"
SPLIT = "train"
CAMERAS = tuple(f"cam{index:02d}" for index in range(1, 11))
CAMERA_CONFIGURATIONS = (
    "f18_aperture10",
    "f24_aperture5",
    "f35_aperture2.4",
    "f50_aperture2.4",
)
CAMERA_CONFIGURATION_FACTS = {
    "f18_aperture10": {"focal_length_mm": 18, "aperture": 10.0},
    "f24_aperture5": {"focal_length_mm": 24, "aperture": 5.0},
    "f35_aperture2.4": {"focal_length_mm": 35, "aperture": 2.4},
    "f50_aperture2.4": {"focal_length_mm": 50, "aperture": 2.4},
}

SCENES_PER_CONFIGURATION = 3_400
CAMERAS_PER_SCENE = 10
EXPECTED_SCENES = len(CAMERA_CONFIGURATIONS) * SCENES_PER_CONFIGURATION
EXPECTED_CANDIDATES = EXPECTED_SCENES * CAMERAS_PER_SCENE
GATE_B_SCREENING_SCENES = {
    "f18_aperture10": {
        "early_three_shot": (351, 352, 353, 355, 357, 358),
        "late_two_shot": (2757, 2758, 2762, 2763, 2764, 2766),
    },
    "f24_aperture5": {
        "early_three_shot": (351, 352, 353, 355, 356, 357),
        "late_two_shot": (2753, 2758, 2760, 2761, 2766, 2767),
    },
    "f35_aperture2.4": {
        "early_three_shot": (350, 351, 352, 354, 355, 359),
        "late_two_shot": (2756, 2761, 2763, 2764, 2765, 2766),
    },
    "f50_aperture2.4": {
        "early_three_shot": (351, 352, 354, 355, 356, 358),
        "late_two_shot": (2754, 2755, 2756, 2757, 2759, 2760),
    },
}

WIDTH = 1_280
HEIGHT = 1_280
FPS = 15.0
NUM_FRAMES = 81
VIDEO_CODEC = "h264"
PIXEL_FORMAT = "yuv420p"
ENCODE_CRF = 18
ENCODE_PRESET = "medium"

PERSON_DETECTOR_NAME = "YOLOX-Nano ONNX"
PERSON_DETECTOR_URL = (
    "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/"
    "0.1.1rc0/yolox_nano.onnx"
)
PERSON_DETECTOR_SHA256 = (
    "c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d"
)
PERSON_DETECTOR_INPUT_SIZE = 416
PERSON_SCORE_THRESHOLD = 0.15
PERSON_NMS_THRESHOLD = 0.45

# Fail-closed composition limits. These are evaluated on the first, middle,
# and final frame of every proposed shot before a target camera is selected.
MIN_DETECTION_RATE = 1.0
MIN_SUBJECT_HEIGHT_RATIO = 0.24
MAX_SUBJECT_HEIGHT_RATIO = 0.76
MIN_HORIZONTAL_SAFE_MARGIN = 0.05
MIN_VERTICAL_SAFE_MARGIN = 0.025
MAX_HORIZONTAL_CENTER_OFFSET = 0.25
MIN_VERTICAL_CENTER = 0.28
MAX_VERTICAL_CENTER = 0.72
MAX_CENTER_DRIFT = 0.18
MAX_ELEVATION_PERCENTILE = 0.60

# Fail-closed visual-readability limits. Luma is decoded directly from the
# limited-range Y plane, where legal black is 16. Every first/middle/final
# shot anchor must pass both the complete-frame and detected-performer tests.
VISUAL_ANALYSIS_SIZE = 160
LIMITED_RANGE_BLACK_Y = 16
MIN_FULL_FRAME_LIMITED_Y_MEAN = 40.0
MIN_PERFORMER_ROI_LIMITED_Y_MEAN = 37.0

# A declared camera move must be visible in the pixels. The score is the
# median, over adjacent frames in a shot, of the 75th percentile absolute
# limited-Y change. The percentile suppresses a moving performer occupying a
# minority of an otherwise locked frame while retaining broad background
# motion caused by camera movement.
MIN_VISIBLE_MOTION_P75 = 2.0
INPUT_HIGH_VISIBLE_MOTION_P75 = 2.5
MIN_TARGET_INPUT_MOTION_RATIO = 0.70

# Editorial safeguards. A target shot cannot trade away materially more
# framing quality than its synchronized Input interval, and every shot/cut
# must provide at least one measurable reason for being in the target edit.
MAX_TARGET_QUALITY_SCORE_DELTA = 0.35
MIN_SHOT_QUALITY_GAIN = 0.08
MIN_SHOT_HEIGHT_DELTA = 0.07
MIN_SHOT_ELEVATION_DELTA = 0.12
MIN_SHOT_MOTION_DELTA = 0.75
MIN_CUT_HEIGHT_DELTA = 0.05
MIN_CUT_ELEVATION_DELTA = 0.10
MIN_CUT_MOTION_DELTA = 0.75

# Fixed correction benchmark: the original 120-camera f18 pool plus these
# exact candidate regressions. Values are zero-based candidate indices.
CORRECTION_REGRESSION_CANDIDATES = (
    62,
    11_422,
    13_385,
    15_950,
    16_215,
    37_006,
    79_602,
    135_439,
)

RAW_LFS_OBJECTS = tuple(
    f"MultiCamVideo-Dataset.part{suffix}"
    for suffix in (
        "aa",
        "ab",
        "ac",
        "ad",
        "ae",
        "af",
        "ag",
        "ah",
        "ai",
        "aj",
        "ak",
        "al",
        "am",
        "an",
        "ao",
        "ap",
    )
)
RAW_LFS_TOTAL_BYTES = 333_044_115_780

PROMPT_CONSTRAINTS = (
    "Preserve subject identity, scene, action, chronology, and frame timing; change only camera "
    "viewpoint, framing, and movement. Keep one full-frame view throughout; use only the listed "
    "hard cuts. No invented or reordered events; no duplicated, dropped, or interpolated frames; "
    "no slow motion, mosaics, split screens, option grids, labels, borders, or UI."
)
