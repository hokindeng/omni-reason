"""Frozen identities for the Task 88 TV2V-to-RV2V conversion."""

TASK_ID = "Task_88"
TASK_NAME = "radar_echo_and_initial_sky_to_ground_sky"
SOURCE_TASK_NAME = "radar_echo_to_ground_sky"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.1.0"

FPS = 6
FRAME_COUNT = 60
WIDTH = 576
HEIGHT = 576

TV2V_REPOSITORY = "example-org/tv2v-reasoning"
TV2V_PRODUCING_COMMIT = "e4976b4489756004d8d12fc5b92bc9c826c57563"
TV2V_FINAL_INVENTORY_SHA256 = (
    "dde9dbc2a638048b98ac1e5f5aa7510fcd1f94153dda5436a671dd554978e331"
)
SOURCE_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_88_radar_echo_to_ground_sky"
)

REFERENCE_PATH = "reference/reference_image1.png"
PROMPT = (
    "Using the initial ground-level sky Reference as the known first Target frame, "
    "translate the synchronized thirty-minute Stanford-area weather-radar time lapse "
    "into the subsequent fixed-rooftop sky evolution. In the radar Input, blank or "
    "background regions mean no displayed echo above the visualization threshold; "
    "colored regions encode radar-reflectivity strength, progressing from blue "
    "(weakest) through green, yellow, and orange to red (strongest). Treat these colors "
    "as precipitation-echo intensity cues rather than literal sky colors, and do not "
    "assume that a blank radar region has no cloud. Preserve the paired source timestamps "
    "and return only the sky video."
)
