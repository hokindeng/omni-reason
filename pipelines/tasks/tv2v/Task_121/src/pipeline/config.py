from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_121"
TASK_NAME = "indoor_video_dehazing"
SOURCE_DATASET = "REVIDE Indoor"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_121_indoor_video_dehazing_data-pipeline/"
    "REVIDE_Indoor/source/REVIDE_inside.zip"
)
ARCHIVE_SHA256 = "aba96b3035ba548df57daeb534619ead85b569f8ab3403574333635db7d68895"
PROMPT = (
    "Remove the visible haze from this indoor video while preserving the original scene, "
    "camera motion, frame timing, framing, colors, textures, and all scene content."
)
PIPELINE_VERSION = "1.0.0-gate-b"
FPS = 8.0
EXPECTED_SEQUENCES = 48
EXPECTED_FRAME_PAIRS = 1_981


@dataclass(frozen=True)
class PipelineConfig:
    output_root: Path
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    expected_sequences: int = EXPECTED_SEQUENCES
    expected_frame_pairs: int = EXPECTED_FRAME_PAIRS
    archive_sha256: str = ARCHIVE_SHA256

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            if not self.candidate_indices or any(index < 0 for index in self.candidate_indices):
                raise ValueError("candidate_indices must contain non-negative zero-based indices")
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")
        if self.expected_sequences <= 0 or self.expected_frame_pairs <= 0:
            raise ValueError("expected inventory counts must be positive")
