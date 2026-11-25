from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_134"
TASK_NAME = "video_frame_interpolation"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = f"{TASK_SLUG}_data-pipeline"
PIPELINE_VERSION = "1.1.0"
SOURCE_DATASET = "X4K1000FPS X-TRAIN"
SOURCE_ARCHIVE_NAME = "encoded_train.tar.gz"
SOURCE_ARCHIVE_BYTES = 14_982_403_670
SOURCE_ARCHIVE_SHA256 = (
    "73ea4d606316575970115c8683f737b805808288b8145974dd460ce7d4bbaa56"
)
SOURCE_MIRROR_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_134_video_frame_interpolation/"
    f"sources/x4k1000fps-{SOURCE_ARCHIVE_SHA256}/"
)
EXPECTED_CANDIDATES = 4_408
EXPECTED_WIDTH = 768
EXPECTED_HEIGHT = 768
EXPECTED_TARGET_FRAMES = 65
INPUT_SOURCE_INDICES = tuple(range(0, EXPECTED_TARGET_FRAMES, 4))
TARGET_SOURCE_INDICES = tuple(range(EXPECTED_TARGET_FRAMES))
INPUT_FPS = 250
TARGET_FPS = 1_000
CANONICAL_CODEC = "h264"
CANONICAL_PIXEL_FORMAT = "yuv420p"
MAX_MEAN_ABSOLUTE_RGB_ERROR = 8.0
MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR = 12.0
MAX_ANCHOR_FRAME_MEAN_ABSOLUTE_RGB_ERROR = 6.0
REGION = "us-east-1"
PROMPT = (
    "Increase the frame rate of this video four times by synthesizing the missing "
    "intermediate frames, preserving the appearance, geometry, and motion of the "
    "original scene."
)
PROMPT_BYTES = (PROMPT + "\n").encode("ascii")
GATE_B_REVIEW_INDICES = (58, 1_443, 3_321, 3_322, 3_327, 3_571)


@dataclass(frozen=True)
class PipelineConfig:
    repository_root: Path
    raw_root: Path
    source_inventory: Path
    output_root: Path
    expected_commit: str
    sample_indices: tuple[int, ...] | None = None
    num_samples: int | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = REGION
    workers: int = 1

    def validate(self) -> None:
        if self.workers not in {1, 2}:
            raise ValueError("workers must be 1 or 2")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError("num_samples and sample_indices are mutually exclusive")
        if self.sample_indices is not None:
            if not self.sample_indices:
                raise ValueError("sample_indices must not be empty")
            if len(set(self.sample_indices)) != len(self.sample_indices):
                raise ValueError("sample_indices must be unique")
            if min(self.sample_indices) < 0 or max(self.sample_indices) >= EXPECTED_CANDIDATES:
                raise ValueError(
                    f"sample_indices must be in 0..{EXPECTED_CANDIDATES - 1}"
                )
        if not self.raw_root.is_dir():
            raise ValueError(f"raw_root does not exist: {self.raw_root}")
        if not self.source_inventory.is_file():
            raise ValueError(f"source_inventory does not exist: {self.source_inventory}")
        if self.s3_prefix is not None and not self.s3_prefix.endswith("/"):
            raise ValueError("s3_prefix must end with /")
