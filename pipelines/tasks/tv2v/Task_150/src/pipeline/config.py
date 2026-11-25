from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_150"
TASK_NAME = "language_grounded_target_tracking"
TASK_MODALITY = "v2v"
DATASET_NAME = "LaSOT-CVPR2019"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.3.0"

SOURCE_FPS = 30.0
EXPECTED_SEQUENCE_COUNT = 1_400
EXPECTED_CATEGORY_COUNT = 70
EXPECTED_SEQUENCES_PER_CATEGORY = 20
EXPECTED_TRAIN_SEQUENCE_COUNT = 1_120
EXPECTED_TEST_SEQUENCE_COUNT = 280
DEFAULT_WINDOW_FRAMES = 96
DEFAULT_STRIDE_FRAMES = 96
DEFAULT_MIN_WINDOW_FRAMES = 32
BOX_COLOR_RGB = (255, 0, 0)
BOX_THICKNESS_PIXELS = 2
MAX_RGB_COLOR_CONVERSION_ERROR = 2
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_150_language_grounded_target_tracking_data-pipeline"
)

PROMPT_TEMPLATE = (
    'Track the target described as "{description}" throughout the video. '
    "In every frame where it is visible, draw a tight red bounding box around it. "
    "Do not draw the box when the target is fully occluded or out of view. "
    "Keep everything else in the video unchanged."
)

PLACEHOLDER_DESCRIPTIONS = frozenset(
    {
        "-",
        "?",
        "n/a",
        "na",
        "none",
        "null",
        "object",
        "placeholder",
        "target",
        "todo",
        "unknown",
    }
)


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path | None
    raw_s3_prefix: str | None
    aws_profile: str | None
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    window_frames: int = DEFAULT_WINDOW_FRAMES
    stride_frames: int = DEFAULT_STRIDE_FRAMES
    min_window_frames: int = DEFAULT_MIN_WINDOW_FRAMES
    split: str = "all"
    formal: bool = False
    manual_exclusions: Path | None = None

    def validate(self) -> None:
        if (self.raw_root is None) == (self.raw_s3_prefix is None):
            raise ValueError("Exactly one of raw_root or raw_s3_prefix is required")
        if self.raw_root is not None and not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if self.raw_s3_prefix is not None and not self.raw_s3_prefix.startswith(
            "s3://"
        ):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
        if self.aws_profile is not None and self.raw_s3_prefix is None:
            raise ValueError("aws_profile is valid only with raw_s3_prefix")
        if self.window_frames <= 0:
            raise ValueError("window_frames must be positive")
        if self.stride_frames <= 0:
            raise ValueError("stride_frames must be positive")
        if not 1 <= self.min_window_frames <= self.window_frames:
            raise ValueError("min_window_frames must be within [1, window_frames]")
        if self.split not in {"all", "train", "test"}:
            raise ValueError("split must be all, train, or test")
        if self.formal and (
            self.window_frames != DEFAULT_WINDOW_FRAMES
            or self.stride_frames != DEFAULT_STRIDE_FRAMES
            or self.min_window_frames != DEFAULT_MIN_WINDOW_FRAMES
            or self.split != "all"
        ):
            raise ValueError(
                "Formal generation requires the canonical all-split "
                "96-frame window, 96-frame stride, and 32-frame minimum tail"
            )
