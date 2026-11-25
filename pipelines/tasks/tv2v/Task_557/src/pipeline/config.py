TASK_ID = "Task_557"
TASK_NAME = "camouflaged_animal_bbox_motion_state_visualization"
PIPELINE_VERSION = "0.1.0"

DATASET = "MoCA: Moving Camouflaged Animals"
DATASET_LICENSE = "CC-BY-4.0"
ARCHIVE_NAME = "MoCA.zip"
ARCHIVE_URL = "https://thor.robots.ox.ac.uk/datasets/MoCA/MoCA.zip"
ARCHIVE_BYTES = 9_917_063_824
ARCHIVE_ETAG = '"5f85c0d6-24f1a6290"'
LICENSE_NAME = "license_MoCA.txt"
LICENSE_URL = "https://thor.robots.ox.ac.uk/datasets/MoCA/license_MoCA.txt"
LICENSE_BYTES = 1_398

SEQUENCES = (
    "goat_0",
    "grasshopper_1",
    "copperhead_snake",
    "lion_cub_1",
    "black_cat_1",
    "arctic_wolf_0",
    "bear",
    "flatfish_1",
)
SOURCE_FRAME_IDS = tuple(range(0, 225, 5))
SAMPLE_FRAME_COUNT = len(SOURCE_FRAME_IDS)
DISPLAY_FPS = 5
OUTPUT_SIZE = (960, 540)
MOTION_NAMES = {"0": "locomotion", "1": "subtle_motion", "2": "still"}

RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_557_camouflaged_animal_bbox_motion_state_visualization_data-pipeline/"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_557_camouflaged_animal_bbox_motion_state_visualization/"
)


def prompt() -> str:
    return (
        "Locate the camouflaged animal in every frame and draw the official tight bounding "
        "box around it. Color the box orange during locomotion, cyan during subtle in-place "
        "motion, and gray while still. Keep the sampled frame order, 5 FPS display cadence, "
        "scene pixels, framing, and geometry unchanged outside the box stroke. Use no text, "
        "mask, trajectory, interpolation, or invented animal position."
    )
