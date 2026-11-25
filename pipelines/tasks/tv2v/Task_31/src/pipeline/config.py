"""Task_31 fixed-window causal-completion contract."""

from __future__ import annotations

from dataclasses import dataclass

TASK_ID = "Task_31"
TASK_NAME = "causal_completion"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = "task31_mmau_causal_completion"
PIPELINE_VERSION = "2.2.0"

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_ROOT = "raw/taxonomy/Task_31_causal_completion/MM-AU"
RAW_URI = f"s3://{RAW_BUCKET}/{RAW_ROOT}/"
FINAL_URI = "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_31_causal_completion/"
REGION = "us-east-2"

WINDOW_FRAMES = 16
OUTPUT_FPS = 10.0
OUTPUT_WIDTH = 640
PROMPT = (
    "The input video begins at a traffic collision. Reconstruct the 16 consecutive "
    "frames immediately before impact, in chronological order."
)

CAP_ANNOTATION_KEY = f"{RAW_ROOT}/cap_text_annotations.xls"
DADA_ANNOTATION_KEY = f"{RAW_ROOT}/dada_text_annotations.xlsx"

GROUP_ORDER = (
    "cap_1-10",
    "cap_11",
    "cap_12-42",
    "cap_43",
    "cap_44-62",
    "dada",
)


@dataclass(frozen=True)
class ArchiveGroup:
    name: str
    dataset: str
    raw_prefix: str
    cap_type_min: int | None = None
    cap_type_max: int | None = None


ARCHIVE_GROUPS = {
    "cap_1-10": ArchiveGroup(
        "cap_1-10", "cap", f"{RAW_ROOT}/CAP-DATA_chunks/1-10/", 1, 10
    ),
    "cap_11": ArchiveGroup(
        "cap_11", "cap", f"{RAW_ROOT}/CAP-DATA_chunks/11/", 11, 11
    ),
    "cap_12-42": ArchiveGroup(
        "cap_12-42", "cap", f"{RAW_ROOT}/CAP-DATA_chunks/12-42/", 12, 42
    ),
    "cap_43": ArchiveGroup(
        "cap_43", "cap", f"{RAW_ROOT}/CAP-DATA_chunks/43/", 43, 43
    ),
    "cap_44-62": ArchiveGroup(
        "cap_44-62", "cap", f"{RAW_ROOT}/CAP-DATA_chunks/44-62/", 44, 62
    ),
    "dada": ArchiveGroup(
        "dada", "dada", f"{RAW_ROOT}/DADA-2000_chunks/"
    ),
}

WEATHER = {1: "sunny", 2: "rainy", 3: "snowy", 4: "foggy"}
LIGHT = {1: "day", 2: "night"}
SCENE = {1: "highway", 2: "tunnel", 3: "mountain", 4: "urban", 5: "rural"}
ROAD = {1: "arterial", 2: "curve", 3: "intersection", 4: "t-junction", 5: "ramp"}
