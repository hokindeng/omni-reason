"""Frozen Task 308 identity, rendering, and runtime configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_308"
TASK_NAME = "repetitive_action_counting_annotation"
TASK_MODALITY = "v2v"
DATASET_NAME = "RepCount Part-A"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"

OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
OUTPUT_FPS = 15.0
EXPECTED_PART_A_VIDEOS = 1_041
EXPECTED_ELIGIBLE_VIDEOS = 1_035
EXPECTED_EXCLUDED_VIDEOS = 6
EXPECTED_ELIGIBLE_CYCLES = 15_513
SPLIT_ORDER = ("train", "valid", "test")
FROZEN_MEDIA_EXCLUSIONS = {
    "train/stu1_10.mp4": ("BOUNDARY_OUTSIDE_DECODED_MEDIA",),
}
OVERLAY_SPEC_VERSION = "task308-bottom-counter-ring/2"
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_308_repetitive_action_counting_annotation_data-pipeline"
)
PROMPT = (
    "Count the repetitions of the action in the video. Overlay a counter at the "
    "bottom that increments by one exactly when each action cycle completes "
    "according to the true cycle boundaries, with a progress ring that fills over "
    "the current cycle and shows a dash when no action is being performed. Keep "
    "everything else in the video unchanged."
)
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
MAX_RENDER_RGB_ERROR = 4
MAX_OUTSIDE_OVERLAY_RGB_ERROR = 0


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    repository_root: Path
    raw_s3_prefix: str = RAW_S3_PREFIX
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    require_official_count: bool = True

    def validate(self) -> None:
        if not self.dataset_root.is_dir():
            raise ValueError(f"RepCountA root does not exist: {self.dataset_root}")
        if not (self.dataset_root / "annotation").is_dir():
            raise ValueError("RepCountA annotation directory is missing")
        if not (self.dataset_root / "video").is_dir():
            raise ValueError("RepCountA video directory is missing")
        if not self.raw_s3_prefix.startswith("s3://"):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
