from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_156"
TASK_NAME = "motion_expression_referring_segmentation"
TASK_MODALITY = "v2v"
DATASET_NAME = "MeViSv2-text-GT"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

SOURCE_SPLITS = ("train", "valid_u")
PRESENTATION_FPS = 10.0
OVERLAY_COLOR_RGB = (255, 0, 0)
OVERLAY_ALPHA_NUMERATOR = 1
OVERLAY_ALPHA_DENOMINATOR = 2
MAX_RGB_COLOR_CONVERSION_ERROR = 2
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_156_motion_expression_referring_segmentation_data-pipeline"
)

HF_REPOSITORY = "FudanCVL/MeViSv2"
HF_REVISION = "ed94977691d86cb670c47815488db6f46709a40d"
ACQUISITION_REPOSITORY = "FudanCVL/MeViS"
ACQUISITION_REVISION = "d495ed56176fa74b9a6a7a3ecf1ea5924d20ef5c"
ACQUISITION_ARCHIVE = "MeViS_release.zip"
ACQUISITION_ARCHIVE_BYTES = 18_414_650_285
ACQUISITION_ARCHIVE_SHA256 = (
    "1f699dfa95db52daaaa38d26d4c3659544a9529fb833e71e994886f287fe8fd3"
)

PROMPT_TEMPLATE = (
    'Segment the object or objects described as "{expression}" throughout the video. '
    "In every frame, overlay a semi-transparent red mask that exactly covers the "
    "described object(s) wherever they are visible. Do not cover any other object, "
    "and keep everything else in the video unchanged."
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
    formal: bool = False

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
