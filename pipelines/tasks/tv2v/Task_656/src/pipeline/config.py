TASK_ID = "Task_656"
TASK_NAME = "radial_chromatic_aberration_correction"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"
FPS = 30
FRAME_COUNT = 120
PROMPT = (
    "Remove the radial chromatic aberration and red/blue edge fringing while preserving "
    "scene content, geometry, motion, framing, frame order, and timing."
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_656_radial_chromatic_aberration_correction_data-pipeline/"
)
SOURCE_REVISION = "5188fdc892565c692c8e05e71cbef920e5fa5e5a"
DEGRADATION_STRATA = (
    {"name": "mild", "red_coefficient": 0.020, "blue_coefficient": -0.020},
    {"name": "medium", "red_coefficient": 0.026, "blue_coefficient": -0.026},
    {"name": "strong", "red_coefficient": 0.034, "blue_coefficient": -0.034},
)
MIN_MEAN_EDGE_DIFFERENCE = 8.0
MIN_PERIPHERAL_EDGE_DIFFERENCE = 10.0
