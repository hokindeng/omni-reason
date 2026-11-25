"""Frozen Task_501 source, selection, and rendering constants."""

from __future__ import annotations


TASK_ID = "Task_501"
TASK_NAME = "nexar_dashcam_pre_event_continuation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
HUMAN_EVALUATOR_LOGIN = "human-reviewer"

DATASET_NAME = "Nexar Collision Prediction"
SOURCE_DATASET = "nexar-ai/nexar_collision_prediction"
SOURCE_URL = "https://huggingface.co/datasets/nexar-ai/nexar_collision_prediction"
SOURCE_REVISION = "aa97deda5a59f00bb7187739053b7c72e14374df"
SOURCE_TREE_SHA = "70e158fffa7714a996498e0520a3c3f942bdc2a3"
SOURCE_SPLIT = "train"
SOURCE_LICENSE = "Nexar Open Data License"

SOURCE_DOCUMENTS = {
    "README.md": {
        "bytes": 4_164,
        "sha256": "edad8be48ad54b390de2ae116f0626ef3d9e7d3ae8eda7831b9d5e0f40bbf90b",
    },
    "LICENSE": {
        "bytes": 2_520,
        "sha256": "9c62949a76b4a3039023a93a31aac964847cbcfcac8376daaa541cc620788824",
    },
    "train/positive/metadata.csv": {
        "bytes": 33_262,
        "sha256": "1a7e4f23d137316475f024f1fa7cf86ca5a99384e1b61318d6b3a4eedfea2d41",
    },
    "train/negative/metadata.csv": {
        "bytes": 25_604,
        "sha256": "677204454437ec4699b22c96bf389578d41822e0023fe015eb4ea04b11d020d3",
    },
}

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = "raw/taxonomy/Task_501_nexar_dashcam_pre_event_continuation/source-v1/"
RAW_MANIFEST_KEY = RAW_PREFIX + "_RAW_SOURCE_MANIFEST.json"
RAW_MANIFEST_VERSION_ID = "LmYXCf6mZMj2jgWhNoy0i9zpOjm9rryt"
RAW_MANIFEST_DIGEST = "0afa7336558b460b4fe6fd67c15afbfae8dbcadc3bf19e4775dee58f50b166af"
RAW_MANIFEST_OBJECT_SHA256 = "3c9c3b6bf82ea5127dd17aed924d9ed8abd11dfa3e5d219965d1db11cb7dc926"
RAW_OWNER_TAG = "task-owner"

EXPECTED_POSITIVE_VIDEOS = 750
EXPECTED_NEGATIVE_VIDEOS = 750
EXPECTED_CANDIDATES = 1_500
MINIMUM_VALID_SAMPLES = 1_000
EXPECTED_VIDEO_BYTES = 25_529_548_265
EXPECTED_RAW_PAYLOAD_BYTES = 25_529_613_815

INPUT_LEAD_SECONDS = 3.0
BOUNDARY_LEAD_SECONDS = 1.0
PROMPT = (
    "Continue the forward-facing dashcam scene through the next second, preserving "
    "the road layout, traffic participants, camera motion, and natural event progression.\n"
)

VIDEO_CODEC = "libx264"
VIDEO_PIXEL_FORMAT = "yuv420p"
VIDEO_CRF = 18
VIDEO_PRESET = "medium"
MINIMUM_FRAMES_PER_WINDOW = 1
MINIMUM_SOURCE_WINDOW_PSNR_DB = 35.0
