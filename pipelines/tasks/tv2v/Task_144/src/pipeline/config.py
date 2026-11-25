"""Frozen Task_144 parameters."""

TASK_ID = "Task_144"
TASK_NAME = "video_instance_identity_tracking"
PIPELINE_NAME = "task144-vipseg-instance-identity"
PIPELINE_VERSION = "1.0.3"
FPS = 5
PROMPT = (
    "Render a frame-aligned instance mask video on a black background. Give every annotated "
    "object instance a distinct color and keep that instance's color unchanged for the complete video."
)
RAW_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_144_video_instance_identity_tracking_data-pipeline/archives/VIPSeg_20220621.zip"
)
BASE_PALETTE = [
    (230, 25, 75),
    (60, 180, 75),
    (255, 225, 25),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
]
