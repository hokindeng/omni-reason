"""Frozen task-wide contract for Task 254."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any

PROMPT = (
    "Estimate the depth of every pixel in the video. Output the same video rendered as a "
    "per-frame depth map using a fixed color scale where warm colors are near and cool colors "
    "are far, render pixels with no valid depth as black, and keep the output aligned frame "
    "by frame with the input."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_254"
    task_name: str = "depth_map_video_rendering"
    modality: str = "v2v"
    pipeline_version: str = "1.0.0"
    source_dataset: str = "ARKitScenes 3DOD RGB-D"
    upstream_repository: str = "https://github.com/apple/ARKitScenes"
    upstream_revision: str = "7283761bf26c27570ec59a5dc0f8686fbff07726"
    upstream_split_csv_sha256: str = (
        "06a0686866f186764ed0b92de1a943529cebd78b4af5b671907c40bb2dcd13e1"
    )
    upstream_license_sha256: str = (
        "1b6a8700127de50c9d56f8f33eb202a64f6f212fd4b133435f7c8b6bccd3db59"
    )
    upstream_download_script_sha256: str = (
        "1eca7fb832aab84c15da8ed5ffe38d4f1f7ffb4256fcfd755ef4b39a31b48137"
    )
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_254_depth_map_video_rendering_data-pipeline/ARKitScenes/v1/3dod/"
    )
    source_sequence_count: int = 5_047
    source_training_count: int = 4_498
    source_validation_count: int = 549
    width: int = 256
    height: int = 192
    fps: float = 10.0
    minimum_segment_frames: int = 50
    maximum_segment_frames: int = 100
    depth_units_per_meter: int = 1_000
    invalid_raw_depth: int = 0
    palette_scale: str = "fixed-task-wide-log-meters"
    palette_stops_m: tuple[float, ...] = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 15.0)
    palette_colors_rgb: tuple[tuple[int, int, int], ...] = (
        (255, 0, 0),
        (255, 96, 0),
        (255, 255, 0),
        (0, 220, 0),
        (0, 255, 255),
        (0, 128, 255),
        (0, 0, 255),
    )
    invalid_color_rgb: tuple[int, int, int] = (0, 0, 0)
    input_crf: int = 6
    input_video_codec: str = "libx264"
    input_video_pixel_format: str = "yuv420p"
    target_crf: int = 0
    target_video_codec: str = "libx264rgb"
    target_writer_pixel_format: str = "rgb24"
    target_video_pixel_format: str = "gbrp"
    video_preset: str = "medium"
    video_threads: int = 1
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            "Task_254",
            "depth_map_video_rendering",
            "v2v",
        ):
            raise ValueError("Task 254 identity is frozen")
        if self.prompt.encode("utf-8") != PROMPT.encode("utf-8"):
            raise ValueError("Task 254 Prompt bytes are frozen")
        if self.prompt.endswith("\n") or "\r" in self.prompt:
            raise ValueError("Task 254 Prompt must not contain a line ending")
        if (self.source_sequence_count, self.source_training_count, self.source_validation_count) != (
            5_047,
            4_498,
            549,
        ):
            raise ValueError("ARKitScenes 3DOD population is frozen")
        if (self.width, self.height, self.fps) != (256, 192, 10.0):
            raise ValueError("Task 254 media geometry/timing is frozen")
        if not 0 < self.minimum_segment_frames <= self.maximum_segment_frames:
            raise ValueError("segment bounds are invalid")
        if len(self.palette_stops_m) != len(self.palette_colors_rgb):
            raise ValueError("palette stop/color counts differ")
        if any(
            left >= right
            for left, right in zip(self.palette_stops_m, self.palette_stops_m[1:])
        ):
            raise ValueError("palette stops must be strictly increasing")
        if self.invalid_raw_depth != 0 or self.invalid_color_rgb != (0, 0, 0):
            raise ValueError("invalid depth must remain pure black")
        if (
            self.input_video_codec,
            self.input_video_pixel_format,
            self.target_video_codec,
            self.target_writer_pixel_format,
            self.target_video_pixel_format,
            self.video_threads,
        ) != (
            "libx264",
            "yuv420p",
            "libx264rgb",
            "rgb24",
            "gbrp",
            1,
        ):
            raise ValueError("deterministic H.264/RGB packaging is frozen")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def digest(self) -> str:
        encoded = json.dumps(
            self.manifest_dict(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
