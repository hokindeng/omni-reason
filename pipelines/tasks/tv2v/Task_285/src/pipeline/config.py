from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

TASK_ID = "Task_285"
TASK_NAME = "segmentation_mask_correction"
TASK_MODALITY = "v2v"
PIPELINE_NAME = TASK_NAME
PIPELINE_VERSION = "0.1.3"

SOURCE_DATASET = "Meta/SA-V"
SOURCE_SPLIT = "train"
SOURCE_REVISION = "official-sa-v-train-shards-sha256-manifest"
SOURCE_SNAPSHOT_URI = (
    "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
    "Task_285_segmentation_mask_correction_data-pipeline/sa-v/source_snapshot/"
)
EXPECTED_TRAIN_SHARDS = 56
EXPECTED_TRAIN_VIDEOS = 50_583
EXPECTED_MANUAL_MASKLETS = 190_316
ANNOTATION_STRIDE = 4
PRESENTATION_FPS = 6.0

OVERLAY_COLOR_RGB = (255, 0, 0)
OVERLAY_ALPHA_NUMERATOR = 1
OVERLAY_ALPHA_DENOMINATOR = 2
MAX_RGB_COLOR_CONVERSION_ERROR = 2
NOISE_MODES = (
    "boundary_erosion",
    "boundary_dilation",
    "temporal_jitter",
    "wrong_object_drift",
    "random_dropout",
)

# These thresholds are used only to select clearly reviewable Gate B examples. They
# do not remove candidates from Full generation or change defect injection.
GATE_B_MIN_TARGET_VISIBLE_FRAMES = 12
GATE_B_MIN_CORRUPTED_FRAMES = 8
GATE_B_MIN_CORRUPTED_TIMELINE_FRACTION = 0.10
GATE_B_MIN_TARGET_MEAN_VISIBLE_AREA_FRACTION = 0.004
GATE_B_MIN_CHANGED_AREA_PER_CORRUPTED_FRAME_FRACTION = 0.001
GATE_B_MIN_CHANGED_TO_TARGET_PIXEL_RATIO = 0.08
GATE_B_MIN_DRIFT_CENTROID_DISTANCE_FRACTION = 0.03
GATE_B_MODE_QUOTAS = {
    "boundary_erosion": 1,
    "boundary_dilation": 2,
    "temporal_jitter": 1,
    "wrong_object_drift": 2,
    "random_dropout": 2,
}

PROMPT = (
    "The red mask overlaid on this video is inaccurate: its boundary may be too "
    "loose or too tight, it may jitter over time, drift onto the wrong object, "
    "or vanish on some frames. Correct it so that the red mask exactly and "
    "consistently covers the intended object in every frame where it is visible, "
    "and keep everything else in the video unchanged."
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
            raise ValueError(
                f"Repository root does not exist: {self.repository_root}"
            )
