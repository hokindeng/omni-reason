"""Frozen Task 612 identity and rendering contract."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_612"
TASK_NAME = "mri_to_radiotherapy_ct_synthesis"
PIPELINE_NAME = "task612_mri_to_radiotherapy_ct_synthesis"
PIPELINE_VERSION = "0.2.1"
CONTRACT_VERSION = "task612-synthrad2023-task1-contiguous-16-v2"
DATASET = "SynthRAD2023 Task 1"
PROMPT = (
    "Convert this sequence of 16 consecutive, spatially aligned axial MR "
    "slices into the corresponding radiotherapy CT appearance. Preserve the "
    "patient anatomy, spatial alignment, slice order, and anatomical continuity "
    "across frames. Produce one CT slice for each MR input slice; do not "
    "duplicate frames or create a static video."
)
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_612_mri_to_radiotherapy_ct_synthesis_data-pipeline/"
)
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}
REGION_ORDER = {"brain": 0, "pelvis": 1}
WIDTH = 512
HEIGHT = 512
FPS = 4
NUM_FRAMES = 16
WINDOW_STRIDE = 16
WINDOW_EDGE_MARGIN = 16
MIN_BODY_FRACTION = 0.01
MR_LOWER_PERCENTILE = 0.5
MR_UPPER_PERCENTILE = 99.5
CT_MIN_HU = -1000.0
CT_MAX_HU = 2000.0


@dataclass(frozen=True)
class Candidate:
    split: str
    region: str
    case_id: str
    window_start: int
    shape_x: int
    shape_y: int
    shape_z: int
    spacing_x: float
    spacing_y: float
    spacing_z: float
    mr_member: str
    ct_member: str
    mask_member: str

    @property
    def source_sample_id(self) -> str:
        window_end = self.window_start + NUM_FRAMES - 1
        return (
            f"{self.region}:{self.case_id}:"
            f"axial-{self.window_start:04d}-{window_end:04d}"
        )


def canonical_sample_id(index: int) -> str:
    if index < 0 or index > 999_999_999:
        raise ValueError("sample index out of range")
    return f"{TASK_ID}_{TASK_NAME}_{index:09d}"


def safe_member(root: Path, member: str) -> Path:
    path = (root / member).resolve()
    resolved_root = root.resolve()
    if resolved_root not in path.parents:
        raise ValueError(f"unsafe source member: {member}")
    return path
