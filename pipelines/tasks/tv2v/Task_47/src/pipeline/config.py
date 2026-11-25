"""Gate-A-approved Task 47 constants and runtime configuration."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_47"
TASK_NAME = "depth_estimation"
PIPELINE_VERSION = "0.3.1"
RAW_S3_URI = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_47_depth_estimation/"
DEFAULT_PROMPT = (
    "Create a frame-aligned depth visualization while preserving the Input video's "
    "frame order, camera viewpoint, geometry, and temporal consistency. Within each "
    "clip, show the nearest valid surfaces in dark purple or blue. As distance from "
    "the camera increases, transition smoothly through cyan, green, and yellow, and "
    "show the farthest valid surfaces in dark red. Show missing or invalid depth in "
    "black."
)
DATASET_ORDER = (
    "TartanAir_V2",
    "NYU_Depth_V2_raw",
    "MPI_Sintel",
    "SANPO_Synthetic",
)
EXPECTED_CANDIDATES = 5_640
LEDGER_SHA256 = "41b0f44a66549fcbc24118bd5ce38954ff45b24fefaba0a8840c9fc81bd1fbdc"
MAX_DEPTH_MM = 0xFFFFFF
NYU_MAX_PAIR_DELTA_SECONDS = 0.030

PIPELINE_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEDGER = PIPELINE_ROOT / "config" / "segment_ledger.csv"


@dataclass(frozen=True)
class PipelineConfig:
    output_root: Path
    generation_commit: str
    raw_root: str = RAW_S3_URI
    ledger: Path = DEFAULT_LEDGER
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if len(self.generation_commit) != 40 or any(
            character not in "0123456789abcdef"
            for character in self.generation_commit
        ):
            raise ValueError("generation_commit must be a full lowercase Git SHA")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.candidate_indices is not None:
            if not self.candidate_indices:
                raise ValueError("candidate_indices cannot be empty")
            if any(value < 0 for value in self.candidate_indices):
                raise ValueError("candidate indices must be non-negative")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate indices must be unique")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
