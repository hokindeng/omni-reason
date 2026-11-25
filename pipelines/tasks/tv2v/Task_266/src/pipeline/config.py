TASK_ID = "Task_266"
TASK_NAME = "analog_head_switching_noise_correction"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
FPS = 24
FRAME_COUNT = 96
PROMPT = (
    "Remove the analog head-switching noise and unstable tearing band at the bottom of the "
    "video while preserving the original scene, motion, framing, color, and timing."
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_266_analog_head_switching_noise_correction/Charades/"
)
SOURCE_ARCHIVE = "Charades_v1_480.zip"
SOURCE_ARCHIVE_SHA256 = "6e8325ffe5d9247dc89cdb507f552927836b24c8565b691dee22e3828a8a73c7"
DEGRADATION_STRATA = (
    {"name": "narrow-mild", "band_fraction": 0.10, "max_shift": 10, "noise_sigma": 8.0},
    {"name": "medium", "band_fraction": 0.15, "max_shift": 18, "noise_sigma": 13.0},
    {"name": "wide-strong", "band_fraction": 0.20, "max_shift": 28, "noise_sigma": 18.0},
)
