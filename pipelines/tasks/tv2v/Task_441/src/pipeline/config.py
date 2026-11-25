TASK_ID = "Task_441"
TASK_NAME = "periodic_flicker_banding_removal"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

PROMPT = (
    "Remove the periodic brightness flicker and horizontal or vertical banding from this video. "
    "Restore stable illumination while preserving the scene, framing, fine detail, frame order, "
    "and timing."
)

DATASET_NAME = "BurstDeflicker"
DATASET_VERSION = "Kaggle version 1"
SOURCE_SPLIT = "BurstFlicker-S/train-resize"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_441_periodic_flicker_banding_removal_data-pipeline/BurstDeflicker-v1"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_441_periodic_flicker_banding_removal/"
)

WINDOW_LENGTH = 6
WINDOW_STARTS = (0, 2, 4)
ROTATED_VARIANT_INDEX = 1
# Source 0195 contains a visible clock transition between its flicker burst
# (06:52) and publisher GT (06:53). Its GT violates this task's scene-content
# and timing contract, so the complete source is excluded deterministically.
MANUALLY_EXCLUDED_SOURCES = {
    "0195": "publisher GT visibly changes the on-screen clock from 06:52 to 06:53",
}
PRESENTATION_FPS = 6
NATIVE_WIDTH = 768
NATIVE_HEIGHT = 512
ENCODE_CRF = 17
ENCODE_PRESET = "medium"
