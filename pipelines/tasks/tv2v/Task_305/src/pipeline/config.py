"""Frozen task-wide constants for Task 305."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PROMPT = (
    "Track the camera's own motion through the scene. Render a fixed-size "
    "top-down mini-map in the bottom-right corner, drawing the path the camera "
    "has traveled so far as a solid line, with a dot for the current position "
    "and an arrow for the current heading, growing frame by frame in sync with "
    "the video. Keep the main video content unchanged."
)

OFFICIAL_DATASET_REPOSITORY_REVISION = "cda4445d0d987758c8a66f2ae868ba3ece6d2682"
OFFICIAL_DOWNLOAD_SCRIPT_SHA256 = (
    "b72fecbba97bb2eea23b11f39bc0e9e718773b3c529c5ee4a79e1edf4af3df98"
)
OFFICIAL_LICENSE_SHA256 = (
    "af418272a3f083e62d5455fc1fb5a2268e620db2c05215b7181ebbe00b45ed24"
)
OFFICIAL_MANIFEST_SHA256 = (
    "b73500db83029b748dc3ac7d6bf2e03d91aa07a3f1a46c7920b6e4496452f00a"
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_305"
    task_name: str = "camera_egomotion_trajectory_visualization"
    pipeline_version: str = "0.2.0"
    source_dataset: str = "DL3DV-10K"
    source_repository_revision: str = OFFICIAL_DATASET_REPOSITORY_REVISION
    official_manifest_uri: str = (
        "https://raw.githubusercontent.com/DL3DV-10K/Dataset/"
        f"{OFFICIAL_DATASET_REPOSITORY_REVISION}/cache/DL3DV-valid.csv"
    )
    official_manifest_rows: int = 10_320
    official_manifest_sha256: str = OFFICIAL_MANIFEST_SHA256
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_305_camera_egomotion_trajectory_visualization_data-pipeline/"
    )
    validation_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/validation/Task_305_camera_egomotion_trajectory_visualization/"
    )
    final_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/final/taxonomy/"
        "Task_305_camera_egomotion_trajectory_visualization/"
    )
    prompt: str = PROMPT
    frames_per_sample: int = 60
    output_fps: int = 10
    window_stride: int = 60
    panel_size: int = 128
    panel_margin: int = 16
    panel_border_width: int = 2
    panel_path_padding: int = 26
    path_width: int = 3
    current_dot_radius: int = 4
    heading_arrow_length: int = 18
    heading_arrow_head_length: int = 7
    heading_arrow_head_half_width: int = 4
    decoded_chroma_guard: int = 4
    panel_background_rgb: tuple[int, int, int] = (18, 24, 32)
    panel_border_rgb: tuple[int, int, int] = (118, 134, 151)
    path_rgb: tuple[int, int, int] = (0, 220, 255)
    current_dot_rgb: tuple[int, int, int] = (255, 214, 10)
    heading_arrow_rgb: tuple[int, int, int] = (255, 132, 54)
    world_up: tuple[float, float, float] = (0.0, 0.0, 1.0)
    minimum_planar_span: float = 1e-6
    rotation_tolerance: float = 5e-3
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_crf: int = 0
    video_threads: int = 1
    maximum_zip_entries: int = 10_000
    maximum_uncompressed_scene_bytes: int = 4_000_000_000

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_305",
            "camera_egomotion_trajectory_visualization",
        ):
            raise ValueError("Task 305 identity is frozen")
        if self.pipeline_version != "0.2.0":
            raise ValueError("Task 305 Draft version is frozen")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 305 Prompt bytes are frozen without a newline")
        if (
            self.frames_per_sample,
            self.output_fps,
            self.window_stride,
            self.panel_size,
            self.panel_margin,
        ) != (60, 10, 60, 128, 16):
            raise ValueError("Task 305 temporal/map geometry is frozen")
        if (
            self.panel_border_width,
            self.panel_path_padding,
            self.path_width,
            self.current_dot_radius,
            self.heading_arrow_length,
            self.heading_arrow_head_length,
            self.heading_arrow_head_half_width,
        ) != (2, 26, 3, 4, 18, 7, 4):
            raise ValueError("Task 305 drawing geometry is frozen")
        if self.panel_size % 2 or self.panel_margin % 2:
            raise ValueError("panel geometry must align to yuv420 chroma blocks")
        if self.panel_path_padding <= self.heading_arrow_length:
            raise ValueError("map padding must keep the heading arrow inside the panel")
        if self.panel_path_padding * 2 >= self.panel_size:
            raise ValueError("map padding leaves no drawable path area")
        if self.decoded_chroma_guard != 4:
            raise ValueError("Task 305 decoded chroma guard is frozen at four pixels")
        if self.video_codec != "libx264" or self.video_pixel_format != "yuv420p":
            raise ValueError("Task 305 browser media contract is frozen")
        if self.video_crf != 0 or self.video_threads != 1:
            raise ValueError("Task 305 deterministic lossless-YUV contract is frozen")
        colors = (
            self.panel_background_rgb,
            self.panel_border_rgb,
            self.path_rgb,
            self.current_dot_rgb,
            self.heading_arrow_rgb,
        )
        if any(
            len(color) != 3 or min(color) < 0 or max(color) > 255 for color in colors
        ):
            raise ValueError("Task 305 colors must be RGB byte triplets")

    @property
    def minimum_frame_width(self) -> int:
        return self.panel_size + 2 * self.panel_margin

    @property
    def minimum_frame_height(self) -> int:
        return self.panel_size + 2 * self.panel_margin

    def as_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
