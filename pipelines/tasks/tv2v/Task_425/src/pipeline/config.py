TASK_ID = "Task_425"
TASK_NAME = "thermal_to_visible_rgb_video_translation"
PIPELINE_VERSION = "0.3.0"

PROMPT = (
    "Translate this synchronized thermal video into the corresponding visible-light RGB video "
    "of the same scene and timeline. Preserve scene geometry, people and vehicle motion, camera "
    "motion, frame order, and timing."
)

DATASET_NAME = "KAIST Multispectral Pedestrian Dataset"
UPSTREAM_REPOSITORY = "https://github.com/SoonminHwang/rgbt-ped-detection"
UPSTREAM_COMMIT = "f238a6103dce54a063fd6438d5f0d4dec8359f76"
UPSTREAM_ARCHIVE = "kaist-cvpr15.tar"
UPSTREAM_MD5 = "fcfc7cfcc1237ad414af64b972f8dc97"

# Raw-first deduplication found the complete publisher archive already stored by Task 36.
# Task 425 reuses this exact versioned object and does not copy it into a new task prefix.
RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_36_thermal_video/"
    "kaist_multispectral/kaist_full.zip"
)
RAW_VERSION_ID = "DW_XLM.DFq_M6Cngni8u.NYIZ41M01kL"
RAW_BYTES = 38_999_029_760
RAW_SHA256 = "69ab15c1cb54e433b2db70c4f83b771190ce91140afd83c369a50ed09bde244c"

FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_425_thermal_to_visible_rgb_video_translation/"
)

# The publisher explicitly reports 20 Hz. No interpolation, duplication, or frame dropping is
# permitted when packaging either modality.
NATIVE_FPS = 20
EXPECTED_WIDTH = 640
EXPECTED_HEIGHT = 480
