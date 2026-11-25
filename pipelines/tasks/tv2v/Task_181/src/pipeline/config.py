from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


TASK_ID = "Task_181"
TASK_NAME = "category_instance_counting"
TASK_MODALITY = "v2v"
DATASET_NAME = "YouTube-VIS 2021"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.2.0"

OUTPUT_FPS = 6.0
OFFICIAL_FRAME_STRIDE = 5
MIN_HIGHLIGHT_FRAMES = 6
FOCUS_FRAMES_PER_INSTANCE = 3
HIGHLIGHT_COLOR_RGB = (255, 0, 0)
BASE_OUTLINE_ALPHA = 0.55
MAX_RGB_COLOR_CONVERSION_ERROR = 2
EXPECTED_TRAIN_VIDEOS = 2_985
EXPECTED_CATEGORIES = 40
OFFICIAL_CATEGORY_NAMES = (
    "airplane",
    "bear",
    "bird",
    "boat",
    "car",
    "cat",
    "cow",
    "deer",
    "dog",
    "duck",
    "earless_seal",
    "elephant",
    "fish",
    "flying_disc",
    "fox",
    "frog",
    "giant_panda",
    "giraffe",
    "horse",
    "leopard",
    "lizard",
    "monkey",
    "motorbike",
    "mouse",
    "parrot",
    "person",
    "rabbit",
    "shark",
    "skateboard",
    "snake",
    "snowboard",
    "squirrel",
    "surfboard",
    "tennis_racket",
    "tiger",
    "train",
    "truck",
    "turtle",
    "whale",
    "zebra",
)
RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_181_category_instance_counting_data-pipeline"
)
PROMPT_TEMPLATE = (
    'Count the "{category}" instances that appear in the video. In every frame, '
    "show a counter in the top-left corner displaying how many distinct {category} "
    "instances have appeared so far. When a new instance appears for the first time, "
    "increase the counter by one and briefly highlight that instance with a red outline. "
    "Do not count the same instance twice if it leaves and comes back, and keep everything "
    "else in the video unchanged."
)
EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class PipelineConfig:
    annotations: Path
    frames_root: Path | None
    frames_archive: Path | None
    output_root: Path
    repository_root: Path
    raw_s3_prefix: str = RAW_S3_PREFIX
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    require_official_counts: bool = True

    def validate(self) -> None:
        if not self.annotations.is_file():
            raise ValueError(f"instances.json does not exist: {self.annotations}")
        if (self.frames_root is None) == (self.frames_archive is None):
            raise ValueError("Exactly one of frames_root or frames_archive is required")
        if self.frames_root is not None and not self.frames_root.is_dir():
            raise ValueError(f"Frame root does not exist: {self.frames_root}")
        if self.frames_archive is not None and not self.frames_archive.is_file():
            raise ValueError(f"Frame archive does not exist: {self.frames_archive}")
        if not self.raw_s3_prefix.startswith("s3://"):
            raise ValueError("raw_s3_prefix must be an s3:// URI")
