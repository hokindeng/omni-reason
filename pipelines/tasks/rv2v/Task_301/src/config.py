"""Task 301 immutable identities and media policy."""

TASK_ID = "Task_301"
TASK_NAME = "multi_camera_reference_guided_video_super_resolution"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
DATASET_NAME = "RealMCVSR"
DATASET_USE_BOUNDARY = {
    "code_license": "AGPL-3.0",
    "dataset_license": "not_stated_on_official_dataset_page",
    "use_scope": "research_validation_only",
}
DATASET_PAGE = "https://junyonglee.me/datasets/RealMCVSR/"
SOURCE_ARCHIVE_BYTES = 226_641_892_344
SOURCE_ARCHIVE_SHA256 = (
    "b185c997cc4d5dcd38a00ec0a7116bb718ed17146211763de7209b34689b46c9"
)
REFVSR_REPOSITORY = "https://github.com/codeslake/RefVSR"
REFVSR_REVISION = "dfc54b023ccf672e506d5beadbac7a50a08b4b63"

INPUT_TREE = "{split}/LRx4/UW/{sequence}"
REFERENCE_TREE = "{split}/LRx2/W/{sequence}"
TARGET_TREE = "{split}/HR/UW/{sequence}"
RAW_PREFIX = (
    "s3://__OMNI_RV2V_BUCKET__/raw/taxonomy/"
    "Task_301_multi_camera_reference_guided_video_super_resolution_data-pipeline/"
)
REFERENCE_PATH = "reference/reference_video.mp4"
FPS = 30
FRAMES_PER_SAMPLE = 81
INPUT_TO_REFERENCE_SCALE = 2
INPUT_TO_TARGET_SCALE = 4

ENCODER_CODEC = "libx264"
ENCODER_PRESET = "medium"
ENCODER_QUANTIZER = 0
ENCODER_PIXEL_FORMAT = "yuv420p"
PROMPT = (
    "Restore the synchronized low-resolution ultra-wide video to its original "
    "high-resolution ultra-wide appearance, using the synchronized wide-angle "
    "reference video while preserving timing, content, motion, and field of view."
)
