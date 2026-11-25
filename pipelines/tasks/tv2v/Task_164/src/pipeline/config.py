from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_164"
TASK_NAME = "screen_video_moire_removal"
PIPELINE_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
PIPELINE_VERSION = "0.2.0"
RAW_S3_URI = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ID}_{TASK_NAME}"
PROMPT = (
    "Remove spatial and temporal screen-capture moire patterns while preserving "
    "the true scene texture, edges, color, motion, framing, and timing."
)
FPS = 30.0
FRAMES_PER_SOURCE = 60
WINDOW_FRAMES = 30
WINDOWS_PER_SOURCE = 2
EXPECTED_SOURCES = 580
EXPECTED_SAMPLES = EXPECTED_SOURCES * WINDOWS_PER_SOURCE


@dataclass(frozen=True)
class PipelineConfig:
    repository_root: Path
    raw_root: Path
    output_root: Path
    expected_commit: str
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    expected_samples: int = EXPECTED_SAMPLES
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = "us-east-2"

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"raw_root is not a directory: {self.raw_root}")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.sample_indices is not None:
            if not self.sample_indices or min(self.sample_indices) < 0:
                raise ValueError("sample_indices must be non-empty and non-negative")
            if len(set(self.sample_indices)) != len(self.sample_indices):
                raise ValueError("sample_indices must be unique")
        if self.expected_samples <= 0:
            raise ValueError("expected_samples must be positive")
