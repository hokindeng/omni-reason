TASK_ID = "Task_199"
TASK_NAME = "dashcam_video_compression_artifact_removal"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"
PROMPT = (
    "Remove H.264 compression artifacts, including blockiness, ringing, and banding, "
    "while preserving the exact scene content, motion, colors, 1280x720 resolution, "
    "frame order, and timing."
)

RAW_ROOT = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_198_Dashcam_Video_Super_Resolution/"
    "SpicyqSama007_nltk_data_bdd100k_3k"
)
SOURCE_DATASET = "BDD100K via SpicyqSama007/nltk_data"
SOURCE_REVISION = "413ad90c4d528ff7b35eafd710dd27b0b8cb9b23"
SOURCE_INVENTORY = {
    "uri": f"{RAW_ROOT}/_ingest/merged/merged_videos.jsonl",
    "bytes": 4_038_675,
    "sha256": "0f79128761cc6878758a859f1ecda954eaca0c8feaffee2c53e19b3cef646185",
    "version_id": "NTI84frPl6v5A.wtPt_7JfQADcsRTsI8",
    "etag": "b1182154a6b25d7b2f4b8a5cdada39f6",
    "checksum_sha256": "D3kSh2HMaHh1ioWfHs2pVOrKDI/q/+4sU+GbPO9kYYU=",
}
RAW_ARCHIVES = {
    "train_00": {
        "uri": f"{RAW_ROOT}/archives/train_00/bdd100k_videos_train_00.zip",
        "filename": "bdd100k_videos_train_00.zip",
        "bytes": 19_796_973_631,
        "sha256": "4bf5621842ab171afa1bfd38cfa8f9aa8ea5fae370276ce2dc146c97ff929170",
        "version_id": "1bIaZsMKDPRr8UekjPDLlU2ecyo6MMQH",
        "etag": "8b4c871b74fd72aa5cda727d4154b58d-2360",
        "checksum_sha256": "k2QEtqjauk/zdwkBjP+7pn7ORatP+/w7mU4OUJDLOSg=-2360",
        "member_split": "train",
        "source_count": 1_000,
    },
    "val_00": {
        "uri": f"{RAW_ROOT}/archives/val_00/bdd100k_videos_val_00.zip",
        "filename": "bdd100k_videos_val_00.zip",
        "bytes": 19_645_350_344,
        "sha256": "1600bc26d8052bc0b7e0d3adf3c404d71f70fe968407c95d8cf972b8653c7f0b",
        "version_id": "sdQaUmGNiNCV9ucRbB4_Zng3fN9S.zHJ",
        "etag": "8c094396ce35d74ef2f58607b9d3dcbf-2342",
        "checksum_sha256": "EhlIW/UV8rFOFEw3RubAmNQmF63jrfHR0iM0X/GL0Do=-2342",
        "member_split": "val",
        "source_count": 1_000,
    },
    "test_00": {
        "uri": f"{RAW_ROOT}/archives/test_00/bdd100k_videos_test_00.zip",
        "filename": "bdd100k_videos_test_00.zip",
        "bytes": 19_672_015_162,
        "sha256": "cb851e5372ed732a092736ef0a665e17d08ff2a929b958663328c1f88de1663b",
        "version_id": "bSiecDsVAkpVsGDJf3I.r7rLL9RWU_VP",
        "etag": "d228c12b79aec7f1aa1968cc97f62fe8-2346",
        "checksum_sha256": "W6Gx+OUII4q6af9aYYBMZ1L23ZEVLQnLn6m+YLs2/Bk=-2346",
        "member_split": "test",
        "source_count": 1_000,
    },
}

SPLIT_ORDER = ("train_00", "val_00", "test_00")
SOURCE_WIDTH = 1280
SOURCE_HEIGHT = 720
FPS = 30
GOP = 60
TARGET_CRF = 17
TARGET_WINDOW_FRAMES = 81
EXPECTED_CANDIDATE_COUNT = 43_806
EXPECTED_WINDOW_FRAME_MIN = 76
EXPECTED_WINDOW_FRAME_MAX = 87
DEGRADATION_PROFILES = (
    {"name": "C30-4M", "crf": 30, "maxrate": "4M", "bufsize": "8M"},
    {"name": "C36-2M", "crf": 36, "maxrate": "2M", "bufsize": "4M"},
    {"name": "C42-1M", "crf": 42, "maxrate": "1M", "bufsize": "2M"},
)
EXPECTED_SOURCE_PROFILE_COUNTS = {
    "C30-4M": 973,
    "C36-2M": 1_014,
    "C42-1M": 1_013,
}
EXPECTED_CANDIDATE_PROFILE_COUNTS = {
    "C30-4M": 14_168,
    "C36-2M": 14_857,
    "C42-1M": 14_781,
}
