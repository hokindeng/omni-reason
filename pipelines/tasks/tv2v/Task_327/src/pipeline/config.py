"""Frozen task and source constants for Task_327."""

TASK_ID = "Task_327"
TASK_NAME = "video-delighting-material-recovery"
SOURCE_DATASET = "Apple Hypersim v1"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_327_video-delighting-material-recovery_data-pipeline/hypersim/v1/"
)
RAW_SCENES_S3_URI = f"{RAW_S3_URI}scenes/"
SHARED_RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_137_video_surface_normal_estimation_data-pipeline/hypersim/v1/"
)
SHARED_RAW_SCENES_S3_URI = f"{SHARED_RAW_S3_URI}scenes/"
CATALOG_FILENAME = "metadata_images_split_scene_v1.csv"
SHARED_RAW_CATALOG_S3_URI = f"{SHARED_RAW_S3_URI}metadata/{CATALOG_FILENAME}"
OFFICIAL_SCENE_BASE_URL = (
    "https://docs-assets.developer.apple.com/ml-research/datasets/"
    "hypersim/v1/scenes"
)
DEFAULT_PROMPT = (
    "Convert the input video into a frame-aligned diffuse-reflectance material "
    "video. Preserve the camera motion, geometry, frame order, and underlying "
    "material colors while removing illumination, cast shadows, and "
    "view-dependent highlights. Encode valid surface pixels as clipped linear "
    "RGB reflectance. Set pixels without valid diffuse-reflectance data to "
    "black; reflective or transparent materials may appear dark or flattened. "
    "Do not produce photorealistic relighting."
)
PIPELINE_VERSION = "0.3.0"

SPLIT_ORDER = ("train", "val", "test")
SOURCE_SIZE = (1024, 768)
OUTPUT_SIZE = (512, 384)
FPS = 10.0
WINDOW_SIZE = 60
MIN_TAIL_SIZE = 20

BRIGHTNESS_WEIGHTS = (0.30, 0.59, 0.11)
BRIGHTNESS_PERCENTILE = 90.0
DESIRED_BRIGHTNESS = 0.8
INPUT_GAMMA = 1.0 / 2.2

EXPECTED_PUBLIC_FRAMES = 74_619
EXPECTED_CANDIDATES = 1_478
EXPECTED_COVERED_FRAMES = 71_403
EXPECTED_FULL_WINDOWS = 677
EXPECTED_TAIL_WINDOWS = 801
