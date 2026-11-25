"""Frozen Task 380 source, window, rendering, and output contract."""

from __future__ import annotations

from dataclasses import dataclass

PROMPT = (
    "Visualize the resident-intruder mouse interaction in this clip. Return "
    "the same top-view video with identity-consistent resident and intruder "
    "seven-keypoint skeletons, mouse heading and resident-to-intruder "
    "direction arrows, and the frame-aligned behavior label attack, "
    "investigation, mount, or other."
)

TASK_ID = "Task_380"
TASK_NAME = "dyadic_mouse_social_behavior_role_visualization"
TASK_ROOT_NAME = f"{TASK_ID}_{TASK_NAME}_data-pipeline"
SOURCE_DATASET = "MARS behavior annotation data"
SOURCE_RELEASE = "1.0"
SOURCE_DOI = "10.22002/D1.2012"
SOURCE_RECORD = "https://data.caltech.edu/records/7mh1s-yph35"
SOURCE_LICENSE = "CC-BY-NC-4.0"
RAW_S3_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/{TASK_ROOT_NAME}/"
FINAL_S3_PREFIX = f"s3://__OMNI_TV2V_BUCKET__/final/taxonomy/{TASK_ID}_{TASK_NAME}/"

SPLIT_ORDER = ("train", "validation", "test_1", "test_2")
ARCHIVE_NAMES = {split: f"{split}.zip" for split in SPLIT_ORDER}
ARCHIVE_BYTES = {
    "train": 57_316_732_146,
    "validation": 33_770_429_880,
    "test_1": 26_569_765_058,
    "test_2": 17_231_607_156,
}
ARCHIVE_MD5 = {
    "train": "7f7db823e7abb33958449f4071f56577",
    "validation": "1d5f94e6ee086769ec4b23ff45b36ee0",
    "test_1": "2c532163cffa26164e301246833ac444",
    "test_2": "a88009a1bc3863886e3782c70c031afe",
}

# These three publisher records have BENTO stop times that address a longer
# timeline than the bundled SEQ member. Without a trustworthy timestamp
# reconciliation contract they are excluded instead of silently relabelled.
GROSS_ALIGNMENT_EXCLUSIONS = frozenset(
    {
        "validation/Mouse457_20180222_18-06-26_003267-017487",
        "validation/Mouse457_20180222_18-29-14_001868-009285",
        "validation/Mouse457_20180222_18-29-14_009408-018640",
    }
)

BODY_PARTS = (
    "nose",
    "ear_1",
    "ear_2",
    "neck",
    "hip_1",
    "hip_2",
    "tail_base",
)
SKELETON_EDGES = (
    (0, 1),
    (0, 2),
    (1, 3),
    (2, 3),
    (3, 4),
    (3, 5),
    (4, 6),
    (5, 6),
)
CANONICAL_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = TASK_ID
    task_name: str = TASK_NAME
    pipeline_version: str = "0.1.0"
    source_dataset: str = SOURCE_DATASET
    source_release: str = SOURCE_RELEASE
    raw_s3_prefix: str = RAW_S3_PREFIX
    width: int = 1024
    height: int = 570
    output_fps: int = 30
    window_frames: int = 240
    stride_frames: int = 240
    expected_recordings: int = 132
    expected_source_frames: int = 1_450_705
    expected_candidates_before_pose_qc: int = 5_850
    min_keypoint_score: float = 0.15
    minimum_valid_points_per_mouse: int = 4
    maximum_invalid_frame_fraction: float = 0.15
    line_width: int = 4
    point_radius: int = 4
    resident_rgb: tuple[int, int, int] = (0, 220, 255)
    intruder_rgb: tuple[int, int, int] = (255, 153, 51)
    interaction_rgb: tuple[int, int, int] = (255, 255, 255)
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    encoder_preset: str = "medium"
    encoder_crf: int = 16
    encoder_threads: int = 1
    prompt: str = PROMPT

    def validate(self, *, frozen_geometry: bool = True) -> None:
        if (self.task_id, self.task_name) != (TASK_ID, TASK_NAME):
            raise ValueError("Task 380 identity is frozen")
        if (
            self.source_dataset != SOURCE_DATASET
            or self.source_release != SOURCE_RELEASE
        ):
            raise ValueError("Task 380 MARS source identity is frozen")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 380 Prompt bytes are frozen without a newline")
        if self.window_frames <= 0 or self.stride_frames != self.window_frames:
            raise ValueError("Task 380 uses positive non-overlapping windows")
        if not 0.0 <= self.min_keypoint_score <= 1.0:
            raise ValueError("keypoint score threshold is invalid")
        if not 0.0 <= self.maximum_invalid_frame_fraction < 1.0:
            raise ValueError("invalid-frame fraction is invalid")
        if not 1 <= self.minimum_valid_points_per_mouse <= len(BODY_PARTS):
            raise ValueError("minimum valid point count is invalid")
        if frozen_geometry and (
            self.width,
            self.height,
            self.output_fps,
            self.window_frames,
            self.stride_frames,
        ) != (1024, 570, 30, 240, 240):
            raise ValueError("formal Task 380 media/window geometry is frozen")
        if self.video_codec != "libx264" or self.video_pixel_format != "yuv420p":
            raise ValueError("Task 380 output codec contract is frozen")
        if not 0 <= self.encoder_crf <= 51 or self.encoder_threads != 1:
            raise ValueError("Task 380 encoder settings are invalid")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def archive_uri(self, split: str) -> str:
        if split not in SPLIT_ORDER:
            raise ValueError(f"unknown MARS split: {split}")
        return f"{self.raw_s3_prefix}upstream/caltechdata-v1.0/{ARCHIVE_NAMES[split]}"


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
