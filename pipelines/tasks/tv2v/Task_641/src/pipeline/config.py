from pathlib import Path


TASK_ID = "Task_641"
TASK_NAME = "anakin_local_appearance_swap"
PIPELINE_VERSION = "0.2.0"
DATASET = "AlexBlck/ANAKIN"
DATASET_REVISION = "978fe26e78ecaaf6562aa249be43c2c690484d0a"
TASK_ROOT = Path(__file__).resolve().parents[2]
SOURCE_PLAN = (
    TASK_ROOT
    / "source_manifests"
    / "2026-09-23_anakin_swap_source_plan.jsonl"
)
SOURCE_PLAN_SHA256 = (
    "0810f2df701b6e85779433e9adfed702a799c2a39608ed93de193768f7879121"
)
SOURCE_PLAN_COUNT = 266
SOURCE_SPLIT_COUNTS = {"train": 180, "validation": 24, "test": 62}
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    f"{TASK_ID}_{TASK_NAME}_data-pipeline/{DATASET_REVISION}/"
)
EXPANSION_RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    f"{TASK_ID}_{TASK_NAME}_data-pipeline/videosham-overlap/{DATASET_REVISION}/"
)

MIN_FRAMES = 16
MIN_DURATION_SECONDS = 0.5
MAX_PAIR_PTS_ERROR_SECONDS = 0.001
MAX_FPS_DELTA = 0.01

CONFIG = {
    "dataset_revision": DATASET_REVISION,
    "candidate_order": "legacy-183-frozen-then-83-authorized-overlap-candidates",
    "input": "publisher-trimmed-video",
    "target": "publisher-edited-video",
    "prompt": "trimmed-publisher-task-field-utf8",
    "video": "native-h264-video-only-remux",
    "rights": "complete-explicit-per-candidate-disposition-required",
    "max_pair_pts_error_seconds": MAX_PAIR_PTS_ERROR_SECONDS,
    "max_fps_delta": MAX_FPS_DELTA,
    "quarantine": "explicit-no-repair-no-id-reassignment; 39 expected technical quarantines",
}
