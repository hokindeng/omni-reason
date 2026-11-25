"""Frozen Gate A constants and CLI configuration for Task 64."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_64"
TASK_NAME = "object_permanence_repair"
PIPELINE_VERSION = "0.3.0"
SOURCE_DATASET = "kubric_movi_a_128x128_1.0.0"
RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_64_object_permanence_repair/movi_a_128/1.0.0/"
)
PROMPT = (
    "Restore the single object that disappears during the middle of the video. "
    "Use its visible appearance and motion before and after the gap to keep the same "
    "object present throughout the missing interval with a plausible, continuous trajectory. "
    "Leave all other objects, the background, camera motion, framing, timing, and video "
    "content unchanged."
)

SPLITS = ("train", "validation")
EXPECTED_SPLIT_COUNTS = {"train": 9703, "validation": 250}
EXPECTED_TOTAL_CANDIDATES = 9953
WIDTH = 128
HEIGHT = 128
FPS = 12.0
FRAME_COUNT = 24
CONTEXT_BEFORE = 7
CORRUPTION_START = 8
CORRUPTION_END = 16
CONTEXT_AFTER = 17
MIN_VISIBILITY_PIXELS = 64
MIN_VISIBLE_CORRUPTION_FRAMES = 5
DILATION_RADIUS = 2
SOURCE_VISIBILITY_WIDTH = 256
SOURCE_VISIBILITY_HEIGHT = 256
ENCODE_CRF = 8
MINIMUM_RGB_PSNR_DB = 35.0
MINIMUM_LUMA_PSNR_DB = 40.0
MINIMUM_LUMA_SSIM = 0.99
QUALITY_COLOR_SPACE = "bt601_luma"
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    manifest_path: Path
    num_samples: int | None = None
    candidate_indices: tuple[int, ...] | None = None
    preflight_only: bool = False
    pipeline_commit: str | None = None

    def validate(self) -> None:
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.candidate_indices is not None:
            raise ValueError("num_samples and candidate_indices are mutually exclusive")
        if self.candidate_indices is not None:
            if not self.candidate_indices or any(
                index < 0 for index in self.candidate_indices
            ):
                raise ValueError(
                    "candidate_indices must contain non-negative output indices"
                )
            if len(set(self.candidate_indices)) != len(self.candidate_indices):
                raise ValueError("candidate_indices must be unique")
        if not self.preflight_only and (
            self.pipeline_commit is None
            or not FULL_COMMIT.fullmatch(self.pipeline_commit)
        ):
            raise ValueError(
                "formal generation requires a full lowercase pipeline_commit"
            )
