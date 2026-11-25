"""Frozen Task 311 identity, source, selection, rendering, and runtime config."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_311"
TASK_NAME = "causal_video_question_answer_visualization"
TASK_MODALITY = "v2v"
DATASET_NAME = "NExT-QA Open-Ended"
PIPELINE_NAME = "task311-nextqa-causal-temporal-answer-banner"
PIPELINE_VERSION = "0.1.3"

SPLIT_ORDER = ("train", "val", "test")
CAUSAL_TYPES = frozenset({"CW", "CH"})
TEMPORAL_TYPES = frozenset({"TC", "TN", "TP"})
ELIGIBLE_TYPES = CAUSAL_TYPES | TEMPORAL_TYPES
QUESTION_TYPE_LABELS = {
    "CW": "causal-why",
    "CH": "causal-how",
    "TC": "temporal-when",
    "TN": "temporal-next",
    "TP": "temporal-previous",
}
MAX_QUESTIONS_PER_VIDEO = 3
MAX_ANSWER_WORDS = 8
EXPECTED_OFFICIAL_ROWS = 52_044
EXPECTED_OFFICIAL_VIDEOS = 5_440
EXPECTED_CAUSAL_TEMPORAL_ROWS = 40_113
EXPECTED_DUPLICATE_QUESTION_ROWS = 24
EXPECTED_POST_EXCLUSION_ROWS = 40_088
EXPECTED_CANDIDATES = 16_271
EXPECTED_ELIGIBLE_VIDEOS = 5_439
EXPECTED_SPLIT_COUNTS = {"train": 11_583, "val": 1_704, "test": 2_984}
EXPECTED_TYPE_COUNTS = {"CH": 1_765, "CW": 8_432, "TC": 3_199, "TN": 2_715, "TP": 160}

OFFICIAL_OE_COMMIT = "a83f8f581191da07675e0fc83074e0dfcf907273"
OFFICIAL_MC_COMMIT = "2432e9724f88ed9f40010e2989f104570a91de4e"
OFFICIAL_FILE_SHA256 = {
    "annotations/NExT-OE/train.csv": "5e20b082a8a30bcd173533f1238c5dcaf7d784f14da89d86be2cc3dd1a9ab150",
    "annotations/NExT-OE/val.csv": "5f2ca097b85ec571a6e73442d0a6faea19c15dfa54cf5a26434eac90a8ef41c5",
    "annotations/NExT-OE/test.csv": "d9aa6022d66ab9bde814911cf357a2dd76a0fbabef16aa74752389d63817e522",
    "annotations/NExT-QA/map_vid_vidorID.json": "1955d89e7a175346faf8d4a582297ff349619231394f59fd7872f459ac8a8685",
}

OUTPUT_WIDTH = 640
OUTPUT_HEIGHT = 360
OUTPUT_FPS = 15.0
OUTPUT_PIXEL_FORMAT = "yuv420p"
INPUT_ENCODER_CRF = 18
TARGET_ENCODER_CRF = 16
ENCODER_PRESET = "medium"
VIDEO_TRACK_TIMESCALE = 90_000
OVERLAY_SPEC_VERSION = "task311-bottom-answer-banner/1"
BANNER_HEIGHT = 72
BANNER_TOP = OUTPUT_HEIGHT - BANNER_HEIGHT
BANNER_RGB = (0, 0, 0)
TEXT_RGB = (255, 255, 255)
TEXT_FONT = "Pillow.load_default"
TEXT_FONT_SIZE = 28
TEXT_MARGIN_X = 20
TEXT_STROKE_WIDTH = 0
# Provisional engineering guards are calibrated on real Smoke before Gate B and must
# not be represented as approved Gate thresholds until that measurement is recorded.
MAX_OUTSIDE_BANNER_MEAN_RGB_ERROR = 2.0
MAX_OUTSIDE_BANNER_P99_RGB_ERROR = 12
MAX_OUTSIDE_BANNER_P999_RGB_ERROR = 32
MAX_BANNER_RENDER_P99_RGB_ERROR = 20
MIN_CHANGED_BANNER_PIXELS_PER_FRAME = 100
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

PROMPT_PREFIX = "Watch the video and answer the following question: "
PROMPT_SUFFIX = (
    " Render the correct answer as text in the fixed banner at the bottom of the "
    "video, keeping the banner style constant and everything else in the video "
    "unchanged."
)
PROMPT_TEMPLATE = PROMPT_PREFIX + "{question}" + PROMPT_SUFFIX
PROMPT_TEMPLATE_SHA256 = hashlib.sha256(PROMPT_TEMPLATE.encode("utf-8")).hexdigest()

SHARED_VIDEO_RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_309_video_object_relation_annotation_data-pipeline"
)
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_311_causal_video_question_answer_visualization_data-pipeline"
)
VALIDATION_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/validation/"
    "Task_311_causal_video_question_answer_visualization"
)
FINAL_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
    "Task_311_causal_video_question_answer_visualization"
)


def prompt_for_question(question: str) -> str:
    if not question or question != question.strip():
        raise ValueError("question must be a non-empty outer-trimmed string")
    if any(character in question for character in "\r\n"):
        raise ValueError("question must be one line")
    return PROMPT_PREFIX + question + PROMPT_SUFFIX


@dataclass(frozen=True)
class PipelineConfig:
    dataset_root: Path
    output_root: Path
    repository_root: Path
    raw_s3_prefix: str = RAW_S3_PREFIX
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    raw_inventory_path: Path | None = None
    source_screening_path: Path | None = None
    formal: bool = False
    require_official_counts: bool = True

    def validate(self) -> None:
        if not self.dataset_root.is_dir():
            raise ValueError(f"NExT-QA dataset root does not exist: {self.dataset_root}")
        if not (self.dataset_root / "annotations" / "NExT-OE").is_dir():
            raise ValueError("NExT-OE annotation directory is missing")
        if not (self.dataset_root / "annotations" / "NExT-QA").is_dir():
            raise ValueError("NExT-QA map directory is missing")
        if not (self.dataset_root / "NExTVideo").is_dir():
            raise ValueError("NExTVideo directory is missing")
        if not self.raw_s3_prefix.startswith("s3://"):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
        if self.formal and (
            self.raw_inventory_path is None or not self.raw_inventory_path.is_file()
        ):
            raise ValueError("formal generation requires the exact Raw inventory JSON")
        if self.formal and (
            self.source_screening_path is None
            or not self.source_screening_path.is_file()
        ):
            raise ValueError(
                "formal generation requires the complete source-screening report"
            )
