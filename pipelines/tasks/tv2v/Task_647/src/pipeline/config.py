from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_647"
TASK_NAME = "road_pothole_binary_mask_video_segmentation"
TASK_MODALITY = "v2v"
DATASET_NAME = "Pothole Videos v3"
PIPELINE_NAME = "task647-pothole-videos-v3"
PIPELINE_VERSION = "1.0.1"

RAW_S3_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_647_road_pothole_binary_mask_video_segmentation_data-pipeline/"
    "pothole_video.zip"
)
RAW_VERSION_ID = "I9_BgV3YwA5jsQ4aRPO1VfLRIp137aSz"
SOURCE_URL = "https://data.mendeley.com/datasets/5bwfg4v4cd/3"
SOURCE_SIZE = 1_025_786_813
SOURCE_SHA256 = "34a98a297f2e29c646cbdada37d820d2c8648e2ed5d15a28f72744d365fe9522"
SOURCE_S3_COMPOSITE_SHA256 = "dpwv7aPQNMJImJxiaNrJmeuVzFMT61H1Dcype5TLbV8=-16"

EXPECTED_COUNTS = {"train": 372, "val": 124, "test": 123}
SPLIT_ORDER = {"train": 0, "val": 1, "test": 2}
EXPECTED_TOTAL = 619
EXPECTED_WIDTH = 1080
EXPECTED_HEIGHT = 1080
EXPECTED_FRAMES = 48
EXPECTED_FPS = 24_000 / 1_001
FPS_TOLERANCE = 0.001
MAX_INTERMEDIATE_MASK_FRACTION = 0.01
MAX_CHROMATIC_MASK_FRACTION = 0.05
MAX_SEVERE_CHROMATIC_MASK_FRACTION = 0.001
SEVERE_CHROMA_THRESHOLD = 16
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
PROMPT = (
    "Segment every road pothole in every frame. Return a temporally aligned "
    "binary mask video with pothole pixels white and all other pixels black. "
    "Preserve frame count, order, timing, viewpoint, and geometry. Return no "
    "RGB overlay, boxes, text, or audio.\n"
)


@dataclass(frozen=True)
class PipelineConfig:
    archive: Path
    output_root: Path
    repository_root: Path
    formal: bool = False
    verify_source: bool = False

    def validate(self) -> None:
        if not self.archive.is_file():
            raise FileNotFoundError(f"Source archive not found: {self.archive}")
        if self.output_root.exists() and not self.output_root.is_dir():
            raise ValueError(f"Output root is not a directory: {self.output_root}")
        if not (self.repository_root / ".git").exists():
            raise ValueError(f"Repository root is not a Git checkout: {self.repository_root}")
