"""Frozen Task 616 identities and media semantics."""

from __future__ import annotations

TASK_ID = "Task_616"
TASK_NAME = "echocardiography_cardiac_cycle_function_visualization"
PIPELINE_NAME = f"{TASK_NAME}_data_pipeline"
PIPELINE_VERSION = "1.2.0"
OWNER = "human-reviewer"

DATASET_NAME = "EchoNet-Synthetic-v1 Dynamic"
DATASET_LICENSE = "Apache-2.0"
DATASET_REVISION = "40cee17"
SOURCE_URL = (
    "https://huggingface.co/datasets/HReynaud/EchoNet-Synthetic-v1/"
    "resolve/40cee17/dynamic.zip"
)
SOURCE_ARCHIVE_BYTES = 6_930_199_795
SOURCE_ARCHIVE_SHA256 = (
    "fbeb7465d7aa5824992a1e5b18e3bbb39027aa225521b45e019683adb4d2a94d"
)
SOURCE_EXPECTED_UNITS = 10_030
SOURCE_EXPECTED_FRAMES = 192
SOURCE_WIDTH = 112
SOURCE_HEIGHT = 112
SOURCE_FILELIST = "FileList.csv"
SOURCE_VIDEO_DIRECTORY = "Videos"

SEGMENTATION_URL = (
    "https://github.com/echonet/dynamic/releases/download/v1.0.0/"
    "deeplabv3_resnet50_random.pt"
)
SEGMENTATION_BYTES = 317_401_511
SEGMENTATION_RELEASE = "echonet/dynamic v1.0.0"

RAW_BUCKET = "__OMNI_RV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_616_echocardiography_cardiac_cycle_function_visualization_data-pipeline/"
)
RAW_SOURCE_URI = f"s3://{RAW_BUCKET}/{RAW_PREFIX}source/dynamic.zip"

REFERENCE_PATH = "reference/reference_video.mp4"
INPUT_SIZE = 448
REFERENCE_WIDTH = INPUT_SIZE
REFERENCE_HEIGHT = INPUT_SIZE
TARGET_WIDTH = INPUT_SIZE
TARGET_HEIGHT = INPUT_SIZE

PROMPT = (
    "Using the input echocardiogram and the answer-free Reference video, whose "
    "panel shows only generic field categories such as PHASE, FRAME, FUNCTION, "
    "and EVENT, create a synchronized cardiac-cycle visualization. Preserve the "
    "source anatomy, frame count, geometry, and timing; fill the Target panel "
    "with the current systolic or diastolic phase, frame position, exact paired "
    "ejection fraction, ED/ES event state, and normalized left-ventricular "
    "volume-proxy trace, and outline the left ventricle."
)

EF_BANDS = (
    (0.0, 40.0, "reduced"),
    (40.0, 50.0, "mildly reduced"),
    (50.0, 101.0, "not reduced"),
)

CANONICAL_ROOT_ENTRIES = frozenset(
    {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json", "reference"}
)
