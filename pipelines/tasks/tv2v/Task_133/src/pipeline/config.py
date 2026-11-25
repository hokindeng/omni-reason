from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_133"
TASK_NAME = "video_saliency_gaze_prediction"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "1.0.0"

DHF1K_DATASET = "DHF1K"
HOLLYWOOD2_DATASET = "Hollywood2-Vig-Dorr-Cox"
EXPECTED_DHF1K_CANDIDATES = 3_497
EXPECTED_HOLLYWOOD2_CANDIDATES = 4_043
EXPECTED_TOTAL_CANDIDATES = 7_540

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_133_video_saliency_gaze_prediction_data-pipeline/"
)
DHF1K_VIDEO_URI = f"{RAW_S3_PREFIX}DHF1K/video.rar"
HOLLYWOOD2_VIDEO_URI = (
    f"{RAW_S3_PREFIX}Hollywood2-Vig-Dorr-Cox/Hollywood2-actions.tar.gz"
)

PROMPT = (
    "Predict where human visual attention focuses in this video and render the "
    "predicted attention as a semi-transparent heat map overlaid on the original "
    "frames, keeping all original content visible."
)
PROMPT_BYTES = (PROMPT + "\n").encode("ascii")

OUTPUT_WIDTH = 512
OUTPUT_HEIGHT = 288
OUTPUT_FPS = 10
OUTPUT_FRAMES = 60
WINDOW_STRIDE = 30
GAUSSIAN_SIGMA = 20.0
GAUSSIAN_KERNEL = 151
OVERLAY_ALPHA = 0.45
SCENE_CUT_MAE_THRESHOLD = 30.0
SCENE_CUT_HISTOGRAM_CORRELATION_MAX = 0.50

CANONICAL_CODEC = "h264"
CANONICAL_PROFILE = "High 4:4:4 Predictive"
CANONICAL_PIXEL_FORMAT = "yuv444p"
VIDEO_CRF = 10
MAX_MEAN_ABSOLUTE_RGB_ERROR = 5.0
MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR = 9.0

REGION = "us-east-1"


@dataclass(frozen=True)
class PipelineConfig:
    repository_root: Path
    output_root: Path
    expected_commit: str
    dhf1k_root: Path | None = None
    dhf1k_inventory: Path | None = None
    hollywood2_video_root: Path | None = None
    hollywood2_gaze_root: Path | None = None
    hollywood2_avi_inventory: Path | None = None
    hollywood2_pts_audit: Path | None = None
    source_filter: str = "all"
    num_samples: int | None = None
    sample_indices: tuple[int, ...] | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = REGION

    def validate(self) -> None:
        if self.source_filter not in {"all", "dhf1k", "hollywood2"}:
            raise ValueError("source_filter must be all, dhf1k, or hollywood2")
        if self.num_samples is not None and self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if self.num_samples is not None and self.sample_indices is not None:
            raise ValueError(
                "num_samples and sample_indices are mutually exclusive"
            )
        if self.sample_indices is not None:
            if not self.sample_indices:
                raise ValueError("sample_indices must not be empty")
            if len(set(self.sample_indices)) != len(self.sample_indices):
                raise ValueError("sample_indices must be unique")
            if min(self.sample_indices) < 0:
                raise ValueError("sample_indices must be non-negative")
            if max(self.sample_indices) >= EXPECTED_TOTAL_CANDIDATES:
                raise ValueError(
                    "sample_indices exceed the frozen Task 133 candidate range"
                )
        if self.source_filter in {"all", "dhf1k"}:
            if self.dhf1k_root is None or not self.dhf1k_root.is_dir():
                raise ValueError("dhf1k_root is required and must exist")
            if (
                self.dhf1k_inventory is None
                or not self.dhf1k_inventory.is_file()
            ):
                raise ValueError(
                    "dhf1k_inventory is required and must exist"
                )
        if self.source_filter in {"all", "hollywood2"}:
            required_directories = {
                "hollywood2_video_root": self.hollywood2_video_root,
                "hollywood2_gaze_root": self.hollywood2_gaze_root,
            }
            for label, path in required_directories.items():
                if path is None or not path.is_dir():
                    raise ValueError(f"{label} is required and must exist")
            if (
                self.hollywood2_avi_inventory is None
                or not self.hollywood2_avi_inventory.is_file()
            ):
                raise ValueError(
                    "hollywood2_avi_inventory is required and must exist"
                )
            if (
                self.hollywood2_pts_audit is None
                or not self.hollywood2_pts_audit.is_file()
            ):
                raise ValueError(
                    "hollywood2_pts_audit is required and must exist"
                )
        if self.s3_prefix is not None and not self.s3_prefix.endswith("/"):
            raise ValueError("s3_prefix must end with /")
