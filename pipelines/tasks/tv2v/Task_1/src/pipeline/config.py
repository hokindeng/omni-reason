from pathlib import Path

TASK_ID = "Task_1"
TASK_NAME = "medical_segmentation"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_1_medical_segmentation_data-pipeline"
VALIDATION_S3_URI = "s3://__OMNI_TV2V_BUCKET__/validation/Task_1_medical_segmentation"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_1_lits_liver_tumor_segmentation"
RAW_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_1_medical_segmentation_data-pipeline")
LOCAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/local/Task_1_medical_segmentation")
VALIDATION_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/validation/Task_1_medical_segmentation")
FINAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/final/taxonomy/Task_1_lits_liver_tumor_segmentation")
TASK_ROOT = Path(__file__).resolve().parents[2]
SOURCE_REGISTRY = TASK_ROOT / "source_registry.draft.json"
PROFILE_REGISTRY = TASK_ROOT / "profile_registry.json"
FPS = 10
WINDOW_SIZE = 60
STRIDE = 60
MIN_FRAMES = 20
PIPELINE_VERSION = "0.5.1-dev"
