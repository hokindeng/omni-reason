"""Frozen Task 465 source census, rendering, and review constants."""

from __future__ import annotations


TASK_ID = "Task_465"
TASK_NAME = "jump-cell-painting-organelle-channel-completion"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_VERSION = "0.3.2"

DATASET = "JUMP Cell Painting cpg0016-jump"
SOURCE_SPLIT = "source_4"
SOURCE_BUCKET = "cellpainting-gallery"
SOURCE_INDEX_PREFIX = "cpg0016-jump/source_4/workspace/load_data_csv/"
BUCKET = "__OMNI_TV2V_BUCKET__"
REGION = "us-east-2"
OWNER_TAG_VALUE = "task-owner"
EXPECTED_CANDIDATES = 957_183
EXPECTED_SOURCE_INDEXES = 277

# A complete 2026-09-20 census pinned every load_data.csv key by byte count and
# single-part ETag, then validated all five distinct channel URIs in every row.
# Runtime discovery must reproduce this aggregate identity before any candidate
# is admitted; added, removed, or replaced upstream indexes fail closed.
RAW_INVENTORY_SHA256 = "6c0c83960f703efae7e54bc04f3c62093e473539ca665b8156bd18076d2eb057"
RAW_INVENTORY_URI = (
    f"s3://{SOURCE_BUCKET}/{SOURCE_INDEX_PREFIX}"
    f"#task465-census-sha256={RAW_INVENTORY_SHA256}"
)

PROMPT = (
    "The input shows DNA rendered in blue and RNA rendered in green. Continue the "
    "same microscopy field by showing, in order, the endoplasmic reticulum (ER) "
    "rendered in orange, the actin/Golgi/plasma membrane (AGP) channel rendered in "
    "magenta, and mitochondria (Mito) rendered in red. All colors are visualization "
    "pseudocolors, not natural cellular colors."
)
CHANNEL_ORDER = ("DNA", "RNA", "ER", "AGP", "Mito")
INPUT_CHANNELS = CHANNEL_ORDER[:2]
CHANNEL_COLORS = {
    "DNA": (40, 90, 255),
    "RNA": (20, 220, 80),
    "ER": (255, 160, 20),
    "AGP": (220, 40, 255),
    "Mito": (255, 40, 40),
}
FRAME_SIZE = 512
IMAGE_SIZE = 480
HEADER_HEIGHT = 32
FPS = 8
FRAMES_PER_CHANNEL = 8
LOW_PERCENTILE = 0.5
HIGH_PERCENTILE = 99.5
INPUT_FRAMES = len(INPUT_CHANNELS) * FRAMES_PER_CHANNEL
TARGET_FRAMES = len(CHANNEL_ORDER) * FRAMES_PER_CHANNEL
# QP 18 H.264 reconstruction error measured on complete-source Full reached
# 6.961421/255 on a legitimate high-frequency AGP field while Input/Target
# prefix MAE stayed 0 and temporal drift stayed below 0.01. Keep a conservative
# fail-closed ceiling above that observed tail while still rejecting visibly
# wrong, blank, or cross-channel segments.
MAX_DECODED_SOURCE_MAE = 8.0

GATE_B_SAMPLE_INDICES = (
    0,
    467_025,
    855_202,
    855_206,
    855_209,
    855_210,
    944_991,
    957_182,
)
GATE_B_SELECTION_REASONS = {
    0: "census start; Batch1 first plate; plate top-left field",
    467_025: "Full-run AGP reconstruction MAE boundary case",
    855_202: "merged Full RNA/AGP codec-tail failure; Batch12 H14 site 1",
    855_206: "merged Full AGP codec-tail failure; Batch12 H14 site 5",
    855_209: "merged Full RNA/AGP/Mito codec-tail maximum; Batch12 H14 site 8",
    855_210: "merged Full AGP codec-tail failure; Batch12 H14 site 9",
    944_991: "Full-run AGP/Mito reconstruction MAE boundary case",
    957_182: "complete source-wide census end; Batch13 final field",
}


def source_index_key(batch: str, plate: str) -> str:
    return f"{SOURCE_INDEX_PREFIX}{batch}/{plate}/load_data.csv"


def canonical_sample_id(ordinal: int) -> str:
    if ordinal < 0 or ordinal >= EXPECTED_CANDIDATES:
        raise ValueError("ordinal is outside the frozen Task 465 census")
    return f"{TASK_SLUG}_{ordinal:09d}"
