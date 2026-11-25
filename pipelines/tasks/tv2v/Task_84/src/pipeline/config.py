from pathlib import Path

TASK_ID = "Task_84"
TASK_NAME = "shadow_consistency_moving_light"
DATASET = "MIT Multi-Illumination in the Wild"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_84_shadow_consistency_moving_light/MIT_Multi_Illumination"
)
VALIDATION_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_84_shadow_consistency_moving_light/runs"
)
FINAL_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_84_shadow_consistency_moving_light"
)
RAW_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_84_shadow_consistency_moving_light/MIT_Multi_Illumination")
LOCAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/local/Task_84_shadow_consistency_moving_light")
VALIDATION_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/validation/Task_84_shadow_consistency_moving_light")
FINAL_OUTPUT_ROOT = Path("/tmp/__OMNI_TV2V_BUCKET__/final/taxonomy/Task_84_shadow_consistency_moving_light")
SPLIT_ORDER = ("test", "train")
LIGHT_PATH = tuple(range(25))
CALIBRATED_DIRECTIONS = (
    (-2.124371, 1.570796), (-1.017222, 1.570796), (2.124371, 1.570796),
    (1.017222, 1.570796), (-1.570796, 0.553574), (1.570796, 0.553574),
    (0.0, 1.017222), (-3.141593, 1.017222), (-1.935660, 1.047198),
    (-1.205932, 1.047198), (-1.570796, 1.570796), (-2.588018, 1.256637),
    (-2.588018, 0.628319), (2.588018, 0.628319), (0.0, 0.0),
    (0.553574, 0.628319), (-0.553574, 0.628319), (-0.553574, 1.256637),
    (0.0, 1.570796), (0.553574, 1.256637), (1.205932, 1.047198),
    (1.935660, 1.047198), (1.570796, 1.570796), (-3.141593, 1.570796),
    (2.588018, 1.256637),
)
PRIVACY_EXCLUDED_SOURCE_IDS = frozenset()
FPS = 8
PIPELINE_VERSION = "2.0.0"
PROMPT = (
    "Show the scene under the 25 calibrated light states in native direction-ID order. "
    "Treat them as discrete states with non-uniform angular jumps, not a smooth sweep. "
    "Keep the camera, geometry, materials, and textures fixed."
)
