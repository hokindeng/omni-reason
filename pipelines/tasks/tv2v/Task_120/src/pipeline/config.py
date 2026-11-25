TASK_ID = "Task_120"
TASK_NAME = "dense_optical_flow_visualization"
PROMPT = (
    "Visualize the forward optical flow between each pair of consecutive video frames. Use red "
    "for leftward motion, cyan for rightward motion, purple for downward motion, and yellow-green "
    "for upward motion. Make faster motion more saturated, reaching full saturation at 40 pixels "
    "of displacement. Show still areas as white and invalid areas as black."
)
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_120_dense_optical_flow_visualization_data-pipeline/"
)
SOURCE_DATASET = "MPI Sintel Optical Flow"
PIPELINE_VERSION = "1.8.0-sintel-clarity"
INPUT_VIDEO_CRF = 18
TARGET_VIDEO_CRF = 0
INPUT_VIDEO_PIXEL_FORMAT = "yuv420p"
TARGET_VIDEO_PIXEL_FORMAT = "yuv444p"
FPS = 24.0
WIDTH = 1024
HEIGHT = 436
MAGNITUDE_SCALE_PX = 40.0
