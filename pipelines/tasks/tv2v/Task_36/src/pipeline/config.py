from pathlib import Path

TASK_ID = "Task_36"
TASK_NAME = "thermal_video"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_36_thermal_video_data-pipeline"
LEGACY_RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_36_thermal_video"
FINAL_ROOT = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_36_thermal_video"
OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/gate-b/Task_36_thermal_video")
ARCHIVES = (
    ("FLIR_ADAS_v2", "raw/taxonomy/Task_36_thermal_video_data-pipeline/FLIR_ADAS_v2/flir_adas_v2.zip"),
)
FLIR_ARCHIVE_VERSION_ID = "93Fah78gnr.1_0nSz2.ckSdd3lXBW8vQ"
KAIST_DATASET = "KAIST_Multispectral_CVPR15"
KAIST_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_36_thermal_video/"
    "kaist_multispectral/kaist_full.zip"
)
KAIST_ARCHIVE_SIZE = 38_999_029_760
KAIST_ARCHIVE_VERSION_ID = "DW_XLM.DFq_M6Cngni8u.NYIZ41M01kL"
KAIST_ARCHIVE_SHA256 = (
    "69ab15c1cb54e433b2db70c4f83b771190ce91140afd83c369a50ed09bde244c"
)
KAIST_TRAIN_MANIFEST = "kaist-cvpr15/imageSets/train-all-01.txt"
KAIST_TEST_MANIFEST = "kaist-cvpr15/imageSets/test-all-01.txt"
KAIST_INDEX_PATH = (
    Path(__file__).resolve().parents[2]
    / "verification"
    / "kaist_full_tar_index_v2.tsv.gz"
)
KAIST_INDEX_SHA256 = (
    "b19670754627f2633e0d7481646672fafa7132f7a513ced6b9e5403d3967cf63"
)
STATIC_EXCLUSION_PATH = (
    Path(__file__).resolve().parents[2]
    / "verification"
    / "static_motion_exclusions_v1.json"
)
STATIC_EXCLUSION_SHA256 = (
    "c6030d6e844505e01811712d0edb32d707a73da773383934b6029986a8e0c952"
)
WINDOW_SIZE = 60
MIN_FRAMES = 20
FPS = 10
KAIST_FPS = 20
WIDTH = 640
HEIGHT = 480
PIPELINE_VERSION = "1.4.0"
PROMPT = "Generate the corresponding paired thermal observation for this visible-light sequence."
VALIDATION_ROOT = f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs"


def validation_s3_uri(generation_run_id: str) -> str:
    return f"{VALIDATION_ROOT}/{generation_run_id}/gate-b"


def final_s3_uri() -> str:
    return FINAL_ROOT
