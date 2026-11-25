from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_132"
TASK_NAME = "outdoor_video_dehazing"
TASK_SLUG = f"{TASK_ID}_{TASK_NAME}"
PIPELINE_NAME = f"{TASK_SLUG}_data-pipeline"
PIPELINE_VERSION = "1.0.1"

SOURCE_DATASET = "HazeWorld five-source outdoor subset"
SOURCE_ARCHIVE_NAME = "HazeWorld.zip"
SOURCE_ARCHIVE_URL = (
    "https://appsrv.cse.cuhk.edu.hk/~jqxu/data/MAP-Net/HazeWorld.zip"
)
SOURCE_ARCHIVE_BYTES = 107_665_874_884
SOURCE_ARCHIVE_LAST_MODIFIED = "Mon, 13 Mar 2023 08:09:11 GMT"
SOURCE_ARCHIVE_ETAG = '"191162dfc4-5f6c3a03f8bfd"'

ALLOWED_SOURCES = ("DDAD", "UA-DETRAC", "VisDrone", "DAVIS", "REDS")
ALLOWED_SPLITS = ("train", "test")
ALLOWED_BETAS = ("0.005", "0.01", "0.02", "0.03")
EXPECTED_LINEAGES = 731
EXPECTED_CANDIDATES = 2_924
EXPECTED_FRAME_PAIRS = 261_016
RAW_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_132_outdoor_video_dehazing_data-pipeline/"
)
SOURCE_PACKAGE_PREFIX = f"{RAW_PREFIX}source/hazeworld-five-source-v1/"
SOURCE_INVENTORY_URI = f"{RAW_PREFIX}manifest/source-inventory.json"

FPS = 10
CANONICAL_CODEC = "h264"
CANONICAL_PIXEL_FORMAT = "yuv420p"
MAX_MEAN_ABSOLUTE_RGB_ERROR = 12.0
MAX_FRAME_MEAN_ABSOLUTE_RGB_ERROR = 18.0
REGION = "us-east-2"
PROMPT = (
    "Remove the haze from this outdoor video and restore the aligned clear scene "
    "while preserving camera motion, frame order, timing, framing, colors, "
    "textures, objects, and all other scene content."
)
PROMPT_BYTES = (PROMPT + "\n").encode("ascii")


@dataclass(frozen=True)
class PipelineConfig:
    repository_root: Path
    source_inventory: Path
    raw_cache_root: Path
    output_root: Path
    expected_commit: str
    sample_indices: tuple[int, ...] | None = None
    num_samples: int | None = None
    s3_prefix: str | None = None
    profile: str | None = None
    region: str = REGION
    workers: int = 1

    def validate(self) -> None:
        if not 1 <= self.workers <= 4:
            raise ValueError("workers must be in 1..4")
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
        if not self.source_inventory.is_file():
            raise ValueError(f"source_inventory does not exist: {self.source_inventory}")
        if self.s3_prefix is not None and not self.s3_prefix.endswith("/"):
            raise ValueError("s3_prefix must end with /")
