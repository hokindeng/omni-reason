from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_644"
TASK_NAME = "rgb_to_diffuse_albedo_video"
PIPELINE_VERSION = "0.1.0"
SOURCE_DATASET = "MPI Sintel"
RAW_ARCHIVE_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_120_dense_optical_flow_visualization_data-pipeline/MPI-Sintel-complete.zip"
)
RAW_ARCHIVE_SHA256 = "bdc80abbe6ae13f96f6aa02e04d98a251c017c025408066a00204cd2c7104c5f"
PROMPT = (
    "Recover the temporally consistent diffuse albedo video from the rendered RGB video, "
    "removing illumination and shading effects while preserving material colors, geometry, "
    "motion, framing, and frame order."
)
FPS = 24.0
WIDTH = 1024
HEIGHT = 436
WINDOW_FRAMES = 24
STRIDE_FRAMES = 1
EXPECTED_SEQUENCES = 23
EXPECTED_CANDIDATES = 540
VIDEO_CRF = 18


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: str
    output_root: Path
    pipeline_commit: str
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            if not self.candidate_indices or any(index <= 0 for index in self.candidate_indices):
                raise ValueError("candidate_indices must contain positive one-based indices")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")

