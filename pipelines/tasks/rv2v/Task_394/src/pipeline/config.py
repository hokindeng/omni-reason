from pathlib import Path

TASK_ID = "Task_394"
TASK_NAME = "synchronized_stereo_rgb_to_disparity_visualization"
TASK_FULL_ID = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.1.0"

SOURCE_ID = "dsec"
SOURCE_DATASET = "DSEC"
SOURCE_SPLIT = "train"
SOURCE_PAGE = "https://dsec.ifi.uzh.ch/dsec-datasets/download/"
SOURCE_LICENSE = "CC-BY-SA-4.0"
SOURCE_LICENSE_URL = "https://creativecommons.org/licenses/by-sa/4.0/"
ADAPTER_ID = "task394-dsec-stereo-image-disparity/1"

FRAME_COUNT = 30
FPS = 10
WIDTH = 640
HEIGHT = 480
MAX_DISPARITY_SOURCE_PIXELS = 192.0
EXPECTED_SEQUENCE_COUNT = 41
EXPECTED_DISPARITY_FRAME_COUNT = 26384
EXPECTED_CANDIDATE_COUNT = 862
EXPECTED_REMAINDER_FRAME_COUNT = 524
EXPECTED_ARCHIVE_BYTES = 237393282254

VALIDATION_FAMILIES = frozenset({"thun_00", "zurich_city_04", "zurich_city_08"})
TEST_FAMILIES = frozenset({"zurich_city_00", "zurich_city_03", "zurich_city_07"})

PROMPT = (
    "Using the synchronized rectified right-camera reference video, convert the "
    "left-camera input video into a frame-aligned disparity visualization. Preserve "
    "the exact frame count, timing, resolution, and driving sequence. Use the fixed "
    "task-wide 0-192 source-pixel Turbo color scale and render invalid disparity "
    "pixels as black."
)
REFERENCE_PATH = "reference/right_camera.mp4"

TASK_ROOT = Path(__file__).resolve().parents[2]
