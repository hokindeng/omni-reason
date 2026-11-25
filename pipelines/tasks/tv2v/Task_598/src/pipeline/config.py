from __future__ import annotations

TASK_ID = "Task_598"
TASK_NAME = "adsorbate_catalyst_relaxation_continuation"
PIPELINE_VERSION = "0.3.0"
DATASET_NAME = "Open Catalyst 2020 (OC20)"
SOURCE_SPLIT = "s2ef_val_id"
SOURCE_ARCHIVE = "s2ef_val_id.tar"
SOURCE_ARCHIVE_SHA256 = (
    "a3f0df863cf7af5d0550db3355469601377a00d48f3dd144c002f423bc54564d"
)
SOURCE_ARCHIVE_BYTES = 1_775_165_440
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_598_adsorbate_catalyst_relaxation_continuation_data-pipeline/"
)
SOURCE_URI = RAW_PREFIX + "source/s2ef_val_id.tar"
PROMPT = (
    "Continue the observed adsorbate-catalyst atomic relaxation using the "
    "subsequent recorded optimization snapshots from the same system."
)

MIN_SNAPSHOTS = 24
MIN_SEGMENT_SNAPSHOTS = MIN_SNAPSHOTS // 2
MAX_SELECTED_SNAPSHOTS = 48
MIN_SEGMENT_MOTION_A = 0.01
WIDTH = 640
HEIGHT = 640
FPS = 3
