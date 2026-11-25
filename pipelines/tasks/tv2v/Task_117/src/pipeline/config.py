"""Configuration constants for Task 117."""

TASK_ID = "Task_117"
TASK_NAME = "fisheye_video_rectification"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_117_fisheye_video_rectification_data-pipeline/"
)
RAW_ARCHIVE_KEY_PREFIX = "official_euroc_1024_16/archives"
SOURCE_DATASET = "TUM VI official EuRoC 1024_16"
SOURCE_LICENSE = "CC BY 4.0"
DEFAULT_PROMPT = (
    "Rectify the fisheye video into a geometrically corrected perspective video "
    "while preserving the scene content and temporal alignment."
)
PRODUCTION_SEQUENCES = ("corridor4", "room1", "slides2")
PIPELINE_VERSION = "1.0.1-gate-b"
CAMERA = "cam0"
WINDOW_SIZE = 80
STRIDE = 80
FPS = 20.0
OUTPUT_SIZE = (800, 640)
SOURCE_FRAME_SHAPE = (1024, 1024)
TARGET_FOCAL_LENGTH = 300.0
