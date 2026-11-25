"""Exact TV2V Task 251 identity plus RV2V adaptation constants."""

TASK_ID = "Task_251"
TASK_NAME = "real_robot_cross_view_translation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.4.0"

FPS = 15
FRAME_COUNT = 60
WIDTH = 320
HEIGHT = 180

REPO = "cadene/droid"
REVISION = "c8fbc029c9786fd4377ea20d9535e86d88199c0f"
INPUT_VIEW = "observation.images.exterior_image_2_left"
TARGET_VIEW = "observation.images.wrist_image_left"
SOURCE_INVENTORY_SHA256 = (
    "f1e42f5206beec2fceae4c494188b4e83bde8b4f3a11d125f4234e88b6234c39"
)

TV2V_REPOSITORY = "example-org/tv2v-reasoning"
TV2V_PRODUCING_COMMIT = "decffb64cd5601dfd810b0cf94e18ead660c50f6"
TV2V_TASK_TREE = "448f03f89e0d1292b0e3415bd7b23895ff8465ac"
SOURCE_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_251_real_robot_cross_view_translation"
)

REFERENCE_PATH = "reference/reference_image1.png"
PROMPT = (
    "Using reference_image1 as the initial wrist-camera view, translate the "
    "synchronized external-camera video into the wrist-camera view of the same "
    "robot episode. Preserve the robot action, scene geometry, and frame-level "
    "timing."
)
