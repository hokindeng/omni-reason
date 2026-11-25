from pathlib import Path

TASK_ID = "Task_6"
TASK_NAME = "autonomous_driving_object_recognition"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_6_autonomous_driving_object_recognition_data-pipeline"
)
RAW_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_6_autonomous_driving_object_recognition_data-pipeline")
OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/final/taxonomy/Task_6_autonomous_driving_object_recognition")
DATASET_ORDER = (
    "synthia_seqs",
    "kitti_step",
    "viper",
    "virtual_kitti_2",
    "carla_lane",
    "laia",
)
FPS = 10
WIDTH = 640
STILL_FRAMES = 16
CLIP_FRAMES = 128
PIPELINE_VERSION = "1.8.5"
