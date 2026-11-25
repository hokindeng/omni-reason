TASK_ID = "Task_357"
TASK_NAME = "blind_bitstream_corrupted_video_recovery"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

PROMPT = (
    "Restore this bitstream-corrupted video by removing blocking, color corruption, "
    "spatial displacement, smearing, and temporal propagation artifacts while preserving "
    "the original scene content, motion, framing, frame order, and timing."
)

DATASET_NAME = "BSCV"
BSCV_UPSTREAM_REPOSITORY = "https://github.com/LIUTIGHE/BSCV-Dataset"
M_GDM_UPSTREAM_REPOSITORY = "https://github.com/Shuyun-Wang/M-GDM"
M_GDM_GATE_B_ARCHIVE = (
    "https://huggingface.co/Shuyun-Wang/M-GDM/resolve/main/DAVIS.tar.gz"
)
RAW_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_357_blind_bitstream_corrupted_video_recovery_data-pipeline"

# The published M-GDM frame archive contains no per-frame timestamps. 24 FPS is a
# deterministic presentation rate; it is not represented as original capture timing.
PRESENTATION_FPS = 24
SOURCE_MANIFEST_SCHEMA = "task357-raw-source-manifest/1"
GATE_B_INVENTORY_SCOPE = "gate-b-public-subset"
FULL_INVENTORY_SCOPE = "complete-upstream-release"

ENCODE_CRF = 10
ENCODE_PRESET = "medium"
