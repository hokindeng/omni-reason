from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_248"
TASK_NAME = "category_conditioned_multi_object_tracking"
TASK_MODALITY = "v2v"
DATASET_NAME = "TAO v1.2"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.2"

OUTPUT_FPS = 4.0
BOX_THICKNESS_PIXELS = 4
LABEL_PADDING_PIXELS = 4
MAX_RGB_COLOR_CONVERSION_ERROR = 2
EXPECTED_TRAIN_VIDEOS = 500
EXPECTED_VALIDATION_VIDEOS = 993
EXPECTED_TRAIN_IMAGES = 18_274
EXPECTED_VALIDATION_IMAGES = 36_562
EXPECTED_TRAIN_TRACKS = 2_833
EXPECTED_VALIDATION_TRACKS = 5_868
EXPECTED_CANDIDATES = 1_552

TAO_HF_REPOSITORY = "chengyenhsieh/TAO-Amodal"
TAO_HF_REVISION = "5604e751e3c1c130e31c81e9e80cee85a5420dfc"
TAO_HF_ARCHIVES = {
    "frames/train/AVA.zip": 7_384_778_815,
    "frames/train/ArgoVerse.zip": 10_675_962_864,
    "frames/train/BDD.zip": 9_699_236_175,
    "frames/train/Charades.zip": 5_454_572_564,
    "frames/train/HACS.zip": 13_837_702_122,
    "frames/train/LaSOT.zip": 11_482_289_418,
    "frames/train/YFCC100M.zip": 3_410_104_357,
    "frames/val/AVA.zip": 12_697_042_116,
    "frames/val/ArgoVerse.zip": 21_129_197_708,
    "frames/val/BDD.zip": 19_131_283_087,
    "frames/val/Charades.zip": 12_724_038_790,
    "frames/val/HACS.zip": 27_288_308_461,
    "frames/val/LaSOT.zip": 22_125_419_752,
    "frames/val/YFCC100M.zip": 6_524_282_044,
}

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_248_category_conditioned_multi_object_tracking_data-pipeline"
)

PROMPT_TEMPLATE = (
    'Track every "{category}" instance in the video. Draw a bounding box around '
    "each {category} instance in every frame where it is visible, give each "
    "instance its own fixed color and instance number, keep the same color and "
    "number when an instance leaves and re-enters the view, and do not mark any "
    "object of other categories. Keep everything else in the video unchanged."
)

EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

# ColorBrewer/Tableau-derived high-contrast colors. Candidate videos contain at
# most ten exhaustive target instances in TAO train+validation v1.2.
INSTANCE_COLORS_RGB = (
    (230, 25, 75),
    (60, 180, 75),
    (0, 130, 200),
    (245, 130, 48),
    (145, 30, 180),
    (70, 240, 240),
    (240, 50, 230),
    (210, 245, 60),
    (250, 190, 212),
    (0, 128, 128),
    (220, 190, 255),
    (170, 110, 40),
)


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path | None
    raw_s3_prefix: str | None
    aws_profile: str | None
    source_inventory: Path | None
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    require_official_counts: bool = True

    def validate(self) -> None:
        if (self.raw_root is None) == (self.raw_s3_prefix is None):
            raise ValueError("Exactly one of raw_root or raw_s3_prefix is required")
        if self.raw_root is not None and not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if self.raw_s3_prefix is not None and not self.raw_s3_prefix.startswith(
            "s3://"
        ):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
        if (
            self.raw_s3_prefix is not None
            and self.raw_s3_prefix.rstrip("/") != RAW_S3_PREFIX
        ):
            raise ValueError(f"Task 248 S3 Raw must be {RAW_S3_PREFIX}")
        if self.aws_profile is not None and self.raw_s3_prefix is None:
            raise ValueError("aws_profile is valid only with raw_s3_prefix")
        if self.source_inventory is not None and not self.source_inventory.is_file():
            raise ValueError(
                f"Source inventory does not exist: {self.source_inventory}"
            )
        if self.formal and self.source_inventory is None:
            raise ValueError(
                "Formal generation requires a version-pinned source inventory"
            )
