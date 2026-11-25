TASK_ID = "Task_373"
TASK_NAME = "synchronized_multiview_pinhole_to_robot_fisheye_video_synthesis"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

DATASET = "TartanAir V2"
UPSTREAM_REPOSITORY = "theairlabcmu/tartanair2"
UPSTREAM_REVISION = "0d2d145e973832742a2aaa04b7d2ebffc8d82817"
ENVIRONMENT = "ArchVizTinyHouseDay"
DIFFICULTY = "Data_hard"
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_373_synchronized_multiview_pinhole_to_robot_fisheye_video_synthesis"
)
FINAL_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_373_synchronized_multiview_pinhole_to_robot_fisheye_video_synthesis"
)

UPSTREAM_PINHOLE_CAMERAS = ("front", "right", "back", "left", "top", "bottom")
INPUT_CAMERA = "front"
TARGET_CAMERA = "fish"

SOURCE_WIDTH = 640
SOURCE_HEIGHT = 640
INPUT_WIDTH = SOURCE_WIDTH
INPUT_HEIGHT = SOURCE_HEIGHT
TARGET_WIDTH = 1000
TARGET_HEIGHT = 1000
FPS = 10
FRAME_COUNT = 32
EXPECTED_FRAME_COUNTS = {
    "P000": 66,
    "P001": 65,
    "P002": 69,
    "P003": 88,
    "P004": 73,
    "P005": 71,
    "P006": 68,
}
EXPECTED_COMMON_FRAME_COUNT = 500
EXPECTED_SAMPLE_COUNT = 14
FULL_WINDOW_STRIDE = 1
FULL_DIFFICULTIES = ("Data_easy", "Data_hard")

PROMPT = (
    "Transform the front-facing pinhole camera video into the corresponding "
    "robot fisheye camera video."
)
