TASK_ID = "Task_250"
TASK_NAME = "reassemble_cross_view_translation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"

FPS = 15
FRAME_COUNT = 60
WIDTH = 320
HEIGHT = 180
SOURCE_WIDTH = 640
SOURCE_HEIGHT = 480
WINDOW_SECONDS = 4.0

DATASET = "REASSEMBLE"
SOURCE_RECORD = "TU Wien Research Data 0ewrv-8cb44"
INPUT_VIEW = "hama1"
TARGET_VIEW = "hand"
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_250_reassemble_cross_view_translation"
PROMPT = "Translate the fixed external-camera video into the synchronized robot hand-camera view of the same assembly interval."
