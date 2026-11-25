"""Frozen Task 318 contract constants."""

TASK_ID = "Task_318"
TASK_NAME = "clean_reference_guided_video_lens_flare_removal"
MODALITY = "v2v"
PIPELINE_NAME = "task318-clean-reference-guided-video-lens-flare-removal"
PIPELINE_VERSION = "3.0.0"

PROMPT = (
    "Remove the temporally varying lens flare from the input video. Preserve the original timing, "
    "framing, resolution, scene content, and motion, and return the corresponding clean video."
)

FPS = 24
WIDTH = 1280
HEIGHT = 720
SOURCE_FRAME_COUNT = 100
SOURCE_CLIP_START = 19
SOURCE_CLIP_END = 99
OUTPUT_FRAME_COUNT = SOURCE_CLIP_END - SOURCE_CLIP_START + 1
VARIANTS_PER_SEQUENCE = 4

REDS_REVISION = "62dc25d16e6f43d2214f1b365023abda86f7a0ae"
FLARE7K_CODE_REVISION = "d1fb66ecb3c75fb3f4bfa715c49ef9265892d56f"
FLARE7K_DRIVE_FILE_ID = "1PPXWxn7gYvqwHX301SuWmjI7IUUtqxab"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_318_clean_reference_guided_video_lens_flare_removal_data-pipeline"
)

ENCODER_CODEC = "libx264"
ENCODER_PIXEL_FORMAT = "yuv420p"
ENCODER_QP = "12"
ENCODER_PRESET = "medium"
