from pathlib import Path

TASK_ID = "Task_15"
TASK_NAME = "background_replacement"
PIPELINE_VERSION = "1.0.1"
FPS = 12.0
GREEN_RGB = (0, 177, 64)
EXPECTED_YUV420P_EXCLUSIONS = {"cat-girl": (911, 480)}
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_15_video_element_editing/"
    "DAVIS/DAVIS-2017-trainval-480p.zip"
)
RAW_ARCHIVE = Path("/tmp/task15-raw/DAVIS-2017-trainval-480p.zip")
OUTPUT_ROOT = Path("/tmp/task15-output")
PROMPT_TEMPLATE = (
    "Replace the solid chroma-key green background with {description}. "
    "Preserve every foreground subject exactly—appearance, silhouette, position, "
    "scale, motion, and timing—and change only the green-background region. "
    "Produce a temporally coherent natural video with no remaining chroma-key green."
)
