from pathlib import Path

TASK_ID = "Task_108"
TASK_NAME = "pedestrian_future_position_edit"
DATASET_NAME = "MOT17 / MOTChallenge pedestrian tracking benchmark"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_108_pedestrian_future_position_edit/mot17-parquet"
CANONICAL_RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_108_pedestrian_future_position_edit_data-pipeline/mot17-parquet"
FINAL_S3_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_108_pedestrian_future_position_edit"
RAW_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_108_pedestrian_future_position_edit_data-pipeline/mot17-parquet")
OUTPUT_ROOT = Path("/tmp/tv2v-output/Task_108_pedestrian_future_position_edit")
CONFIG_PATH = Path(__file__).resolve().parents[2] / "config"
PIPELINE_VERSION = "0.25.3"
INPUT_FRAME_COUNT = 51
TARGET_FRAME_COUNT = 31
FUTURE_HORIZON_RAW_FRAMES = 20
SOURCE_FPS = 30.0
MINIMUM_VISIBILITY = 0.9
MINIMUM_BBOX_VISIBLE_FRACTION = 0.8
MINIMUM_NORMALIZED_FUTURE_DISPLACEMENT = 0.25
MAXIMUM_CURRENT_FUTURE_IOU = 0.5
