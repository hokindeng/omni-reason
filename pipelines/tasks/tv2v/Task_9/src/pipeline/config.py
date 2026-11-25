"""Stable task definition and default paths for Task 9."""

from pathlib import Path

TASK_ID = "Task_9"
TASK_NAME = "old_film_restoration"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"

RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_9_old_film_restoration_data-pipeline"
)
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_9_old_film_restoration"
VALIDATION_S3_URI = "s3://__OMNI_TV2V_BUCKET__/validation/Task_9_old_film_restoration/runs"
RAW_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_9_old_film_restoration_data-pipeline"
)
LOCAL_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/local/Task_9_old_film_restoration"
)
VALIDATION_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/validation/Task_9_old_film_restoration"
)
FINAL_OUTPUT_ROOT = Path(
    "/tmp/__OMNI_TV2V_BUCKET__/final/taxonomy/Task_9_old_film_restoration"
)
# Historical recovery scripts import OUTPUT_ROOT directly. New generation uses stage-specific roots.
OUTPUT_ROOT = FINAL_OUTPUT_ROOT

REGION = "us-east-2"
FPS = 10
WIDTH = 640
PIPELINE_VERSION = "5.0.0"

REDS_DATASET = "REDS (REalistic and Dynamic Scenes)"
VIMEO_DATASET = "Vimeo-90K (denoising split)"
EXPECTED_REDS_VALIDATION = 30
EXPECTED_REDS_TRAIN = 240
EXPECTED_REDS_SEQUENCES = EXPECTED_REDS_VALIDATION + EXPECTED_REDS_TRAIN
WINDOW_FRAMES = 20
WINDOW_STRIDE = 20
WINDOWS_PER_SEQUENCE = 5
EXPECTED_REDS_TOTAL = EXPECTED_REDS_SEQUENCES * WINDOWS_PER_SEQUENCE
VIMEO_NATIVE_FRAMES = 7
EXPECTED_VIMEO_SEQUENCES = 7824
EXPECTED_TOTAL = EXPECTED_REDS_TOTAL + EXPECTED_VIMEO_SEQUENCES

PROMPT_REDS = (
    "Remove the motion blur from this video and restore a sharp version. "
    "Preserve the exact scene content, frame order, motion, colours, textures, resolution, and "
    "framing; do not crop, recolour, add, or remove anything."
)
PROMPT_VIMEO = (
    "Remove the additive noise from this video and restore a clean version. "
    "Preserve the exact scene content, frame order, motion, colours, textures, resolution, and "
    "framing; do not crop, recolour, add, or remove anything."
)
