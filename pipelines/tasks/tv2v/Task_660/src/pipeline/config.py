from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_660"
TASK_NAME = "human_motion_trail_overlay_video"
TASK_MODALITY = "v2v"
DATASET_NAME = "Procedural Human Action Videos (PHAV) v2"
PIPELINE_NAME = "task660-phav-human-motion-trail-overlay"
PIPELINE_VERSION = "0.4.0"

WIDTH = 340
HEIGHT = 256
FPS = 30.0
FULL_SAMPLE_COUNT = 3_000
TRAIL_HISTORY_FRAMES = 15
TRAIL_HISTORY_SECONDS = 0.5
CURRENT_OUTLINE_WIDTH_PIXELS = 2
CURRENT_OUTLINE_COLOR_RGB = (255, 240, 0)
TRAIL_RECENT_COLOR_RGB = (255, 64, 32)
TRAIL_OLDEST_COLOR_RGB = (32, 160, 255)
TRAIL_RECENT_ALPHA = 0.50
TRAIL_OLDEST_ALPHA = 0.12
INPUT_CRF = 18
TARGET_CRF = 16
EXPECTED_RGB_WHOLE_MAE_MAX = 8.0
EXPECTED_RGB_FRAME_MAE_MAX = 12.0
PRESERVED_BACKGROUND_MAE_MAX = 6.0

RAW_S3_PREFIX = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_660_human_action_active_region_mask_video_data-pipeline/phav-v2/"
)

RGB_TORRENT_INFOHASH = "7a8b49530d40331d4fbdf0511844d52996683196"
SEMANTIC_TORRENT_INFOHASH = "67c77d6a9363e640c8a0ce7f7d2a028f50a9cd55"
INSTANCE_TORRENT_INFOHASH = "109e763bb419a96165494bf50b60a39df38f4720"
FLOW_TORRENT_INFOHASH = "52719e28efd10da65fa9ed1539792988e0f5bcf3"
LICENSE = "CC BY-NC-SA 4.0"

EXPECTED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}

PROMPT = (
    "Visualize the visible human motion history in this video. Preserve the original "
    "RGB frames, frame count, order, timing, viewpoint, and geometry. Draw a two-pixel "
    "bright-yellow outline around every currently visible human, then overlay only "
    "the preceding fifteen frames of visible human silhouettes as a causal fading "
    "trail: recent history is orange-red at higher opacity and older history "
    "transitions to cyan-blue at lower opacity. Do not use future frames, predict "
    "motion, track identity, or add text, boxes, arrows, or audio.\n"
)

@dataclass(frozen=True)
class PipelineConfig:
    source_root: Path
    source_inventory: Path
    output_root: Path
    repository_root: Path
    ffmpeg: str = "ffmpeg"
    ffprobe: str = "ffprobe"
    formal: bool = False
    expected_inventory_sha256: str | None = None

    def validate(self) -> None:
        if not self.source_root.is_dir():
            raise FileNotFoundError(f"Source root not found: {self.source_root}")
        if not self.source_inventory.is_file():
            raise FileNotFoundError(
                f"Source inventory not found: {self.source_inventory}"
            )
        if self.output_root.exists() and not self.output_root.is_dir():
            raise ValueError(f"Output root is not a directory: {self.output_root}")
        if not (self.repository_root / ".git").exists():
            raise ValueError(
                f"Repository root is not a Git checkout: {self.repository_root}"
            )
        if self.formal and self.expected_inventory_sha256 is None:
            raise ValueError(
                "Formal generation requires --expected-inventory-sha256"
            )
