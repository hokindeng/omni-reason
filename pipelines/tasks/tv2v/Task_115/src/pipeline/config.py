from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_115"
TASK_NAME = "video_semantic_segmentation"
TASK_MODALITY = "v2v"
DATASET_NAME = "VSPW-480P"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.6.0"

SOURCE_SPLITS = ("train", "val", "test")
FRAME_COUNT = 45
FPS = 15.0
INPUT_CRF = 18
TARGET_CRF = 1
MIN_INPUT_RGB_PSNR_DB = 29.5
MAX_TARGET_INTERIOR_CHANNEL_ERROR = 14
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_115_video_semantic_segmentation"
)
SOURCE_ARCHIVE_KEY = "vspw/VSPW_480P.tar"
SOURCE_ARCHIVE_BYTES = 14_843_646_874
SOURCE_ARCHIVE_SHA256 = (
    "3f350427005c01efab49fc951af21e542a473f586107d5eb841174af51d13f4f"
)
REPAIR_ARCHIVE_KEY = "vspw/VSPW_988_repair.tar"
REPAIR_ARCHIVE_BYTES = 1_904_640
REPAIR_ARCHIVE_SHA256 = (
    "241f1686b49fc72b1fcd394e35138700053cb3779391dfd7e8703a0b13bac960"
)
REPAIRED_SEQUENCE_ID = "988_f_Xvy_DCPt8"
LABEL_DICTIONARY_RELATIVE_PATH = "label_num_dic_final.json"
LABEL_DICTIONARY_SHA256 = (
    "5342d178c358a54f226a332748bf75b0555e4afabcbdfdc49417f11ababfa0fb"
)
UPSTREAM_DOWNLOAD_REPOSITORY = "VSPW-dataset/VSPW-dataset-download"
UPSTREAM_DOWNLOAD_REVISION = "dd0acea3836074dd282d55cc386477268a6a5ecf"
UPSTREAM_BASELINE_REPOSITORY = "VSPW-dataset/VSPW"
UPSTREAM_BASELINE_REVISION = "2dcd3fc04ca44d6ff2a3a9b9e4cd9da4ed5e6f30"

PROMPT_PREAMBLE = (
    "Perform semantic segmentation on every frame. Return a temporally aligned "
    "per-pixel VSPW label video. Use only these category colors for this sample:"
)
PROMPT_CLOSING = (
    "Preserve frame count, order, timing, and geometry. Return no source-RGB "
    "overlay or audio."
)


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if not self.repository_root.is_dir():
            raise ValueError(f"Repository root does not exist: {self.repository_root}")
