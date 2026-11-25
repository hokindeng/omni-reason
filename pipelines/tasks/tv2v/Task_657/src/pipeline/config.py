TASK_ID = "Task_657"
TASK_NAME = "temporal_frame_echo_removal"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
FPS = 30
FRAME_COUNT = 72
PROMPT = (
    "Remove the delayed-frame echo and motion-trail ghosting while preserving scene content, "
    "geometry, motion, framing, frame order, and timing."
)
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_657_temporal_frame_echo_removal_data-pipeline/"
)
DEGRADATION_STRATA = (
    {"name": "short-single", "delays": (2,), "weights": (0.28,)},
    {"name": "medium-double", "delays": (3, 7), "weights": (0.22, 0.12)},
    {"name": "long-trail", "delays": (4, 9, 14), "weights": (0.18, 0.10, 0.06)},
)
