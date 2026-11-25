"""Frozen Gate-A-approved Task 62 parameters."""

TASK_ID = "Task_62"
TASK_NAME = "video_depth_enhancement"
PIPELINE_NAME = "task_62_sintel_stereo"
PIPELINE_VERSION = "1.0.0"
PASSES = ("clean", "final")
FPS = 24
WIDTH = 1024
HEIGHT = 436
MAX_FRAMES = 128
EXPECTED_CANDIDATES = 46
BASELINE_CM = 10
PROMPT = (
    "Generate the synchronized right-eye stereo view of this video as if the camera moved "
    "10 centimeters to the right, parallel to the image plane. Preserve the scene, subjects, "
    "motion, timing, lighting, and render style."
)
RAW_ROOT = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_62_video_depth_enhancement/training"
