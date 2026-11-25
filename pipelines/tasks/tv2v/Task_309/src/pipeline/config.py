"""Frozen Task 309 identity, source, media, and rendering configuration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_309"
TASK_NAME = "video_object_relation_annotation"
TASK_MODALITY = "v2v"
DATASET_NAME = "VidOR"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.4.0"
EXPECTED_SOURCE_VIDEOS = 7_835
EXPECTED_CANDIDATES = 4_802
EXPECTED_TRAINING = 7_000
EXPECTED_VALIDATION = 835
EXPECTED_OBJECT_CATEGORIES = 80
EXPECTED_PREDICATES = 50
HUMAN_OBJECT_CATEGORIES = frozenset({"adult", "child", "baby"})
SPLIT_ORDER = ("training", "validation")
OFFICIAL_VIDEO_ARCHIVES = frozenset(
    {
        *(f"training-video-part{index}.zip" for index in range(1, 9)),
        "validation-video.zip",
    }
)
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_309_video_object_relation_annotation_data-pipeline"
)
VALIDATION_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/Task_309_video_object_relation_annotation"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/Task_309_video_object_relation_annotation"
)
PROMPT = (
    "Detect people and the relations between people in the video. Draw each "
    "annotated person's bounding box with a stable identity color and its person "
    "class plus identity number. During each annotated person-to-person relation "
    "interval, show a text tuple in subject-ID:predicate:object-ID order that "
    "appears and disappears exactly at the true start and end frames. Do not draw "
    "boxes or relation tuples for non-human objects. Do not draw relation arrows "
    "or connector lines. Keep everything else in the video unchanged."
)
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
SPATIAL_PREDICATES = frozenset(
    {
        "above",
        "away",
        "behind",
        "beneath",
        "in_front_of",
        "inside",
        "next_to",
        "towards",
    }
)
OVERLAY_SPEC_VERSION = "task309-vidor-human-relations/4"
TEXT_SCALE_MULTIPLIER = 1.5
RELATION_TEXT_SCALE_RATIO = 0.88
VIDEO_CODEC = "libx264"
VIDEO_CRF = 0
VIDEO_PIXEL_FORMAT = "yuv444p"
VIDEO_COLOR_SPACE = "bt709"
VIDEO_COLOR_RANGE = "tv"
OVERLAY_MASK_GUARD_PIXELS = 2
MAX_OUTSIDE_OVERLAY_RGB_ERROR = 0
MAX_RENDER_RGB_ERROR = 8
MAX_CONCURRENT_RELATIONS = 16


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    repository_root: Path
    video_archive_names: tuple[str, ...]
    raw_s3_prefix: str = RAW_S3_PREFIX
    raw_source_receipt: Path | None = None
    formal: bool = False
    require_official_counts: bool = True

    def validate(self) -> None:
        if not self.dataset_root.is_dir():
            raise ValueError(f"VidOR dataset root does not exist: {self.dataset_root}")
        for split in SPLIT_ORDER:
            if not (self.dataset_root / "annotations" / split).is_dir():
                raise ValueError(f"VidOR annotation split is missing: {split}")
        if (
            not self.video_archive_names
            or len(self.video_archive_names) != len(set(self.video_archive_names))
            or any(not name.endswith(".zip") for name in self.video_archive_names)
        ):
            raise ValueError("video_archive_names must be unique ZIP filenames")
        if self.require_official_counts and not set(self.video_archive_names) <= OFFICIAL_VIDEO_ARCHIVES:
            raise ValueError("video_archive_names contains a non-official VidOR video archive")
        if not self.raw_s3_prefix.startswith("s3://"):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
        if self.formal and (
            self.raw_source_receipt is None or not self.raw_source_receipt.is_file()
        ):
            raise ValueError("formal generation requires the complete Raw source receipt")
