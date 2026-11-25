"""Frozen Task_556 SA-FARI source and rendering contract."""

TASK_ID = "Task_556"
TASK_NAME = "wildlife_instance_mask_tracking_visualization"
PIPELINE_VERSION = "0.2.3"
SOURCE_DATASET = "SA-FARI"
SOURCE_PAGE = "https://www.conservationxlabs.com/sa-fari"
SOURCE_LICENSE = "CC BY-NC 4.0"
ANNOTATION_FPS = 6
EXPECTED_TRAIN_VIDEOS = 10_776
EXPECTED_TEST_VIDEOS = 833

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_556_wildlife_instance_mask_tracking_visualization_data-pipeline"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_556_wildlife_instance_mask_tracking_visualization"
)

OUTPUT_WIDTH = 960
OUTPUT_HEIGHT = 540
OUTPUT_CRF = 18
OUTPUT_THREADS = 1
MASK_ALPHA = 0.45
CONTOUR_WIDTH = 5
PALETTE_RGB = (
    (0, 230, 255),
    (255, 70, 70),
    (70, 255, 110),
    (255, 80, 230),
    (80, 140, 255),
    (255, 170, 40),
    (150, 90, 255),
    (40, 230, 170),
)

PROMPT = (
    "Track every publisher-annotated animal in this complete camera-trap sequence and return "
    "the same sequence with each animal's exact publisher segmentation mask shown as a "
    "translucent fill and high-contrast contour. Keep one stable color for the same animal "
    "identity across all frames, use different colors for different identities, add no text, "
    "and preserve the scene, framing, annotation-cadence FPS, frame order, and full timing."
)

# Eight official test sequences: eight species, eight locations, 20--49 s at the publisher's
# released 6 FPS annotation cadence. Order is frozen and intentionally spans day/night, single/
# multi-animal, forest/open terrain, and short/long motion patterns.
GATE_B_VIDEO_NAMES = (
    "sa_fari_000037",  # red river hog, R198
    "sa_fari_000239",  # blue duiker, R464
    "sa_fari_000165",  # African elephant, R118
    "sa_fari_000720",  # Peters's duiker, R517
    "sa_fari_000689",  # fox, barbs8
    "sa_fari_000762",  # wolf, barbs21
    "sa_fari_000136",  # badger, campo1
    "sa_fari_000483",  # porcupine, colpa_012
)
