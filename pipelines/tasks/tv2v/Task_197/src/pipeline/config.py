TASK_ID = "Task_197"
TASK_NAME = "temporal_auto_white_balance_pumping_correction"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
FPS = 24
FRAME_COUNT = 96
PROMPT = (
    "Remove temporal auto-white-balance pumping and color-cast flicker while preserving "
    "the real illumination changes, motion, scene content, framing, and timing."
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_197_temporal_auto_white_balance_pumping_correction/"
)
DEGRADATION_STRATA = (
    {"name": "mild-slow", "frequency_hz": 0.75, "amplitude": 0.12},
    {"name": "medium", "frequency_hz": 1.0, "amplitude": 0.18},
    {"name": "strong-fast", "frequency_hz": 1.5, "amplitude": 0.24},
)

