from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_336"
TASK_NAME = "mask-guided_video_object_segmentation"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.0"
DATASET_NAME = "MOSEv2"
DATASET_REVISION = "24bd8fc5f5ab824a482b5f6dcf472e3a3ef5c704"
RAW_S3_PREFIX = "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_336_mask-guided_video_object_segmentation_data-pipeline/"
WINDOW_FRAMES = 81
WINDOW_STRIDE = 35
PRESENTATION_FPS = 10.0
OVERLAY_COLOR = (255, 0, 0)
OVERLAY_ALPHA_NUMERATOR = 1
OVERLAY_ALPHA_DENOMINATOR = 2
PROMPT = (
    "Segment the object indicated by the semi-transparent red mask in the first frame "
    "throughout the video. Output a binary mask video with the target object in white "
    "and the background in black in every frame."
)
EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


@dataclass(frozen=True)
class PipelineConfig:
    raw_root: Path
    meta_json: Path
    output_root: Path
    repository_root: Path
    formal: bool = False
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"

    def validate(self) -> None:
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        if not self.meta_json.is_file():
            raise ValueError(f"Metadata does not exist: {self.meta_json}")
        for name in ("JPEGImages", "Annotations"):
            if not (self.raw_root / name).is_dir():
                raise ValueError(f"Raw root is missing {name}")
