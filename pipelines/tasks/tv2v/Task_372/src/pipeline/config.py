"""Frozen task-wide contract for Task 372."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


COLOR_SCALE_ANCHORS = (
    (0.5, (48, 18, 59), "dark purple"),
    (10.0, (70, 102, 221), "blue"),
    (20.0, (42, 185, 238), "cyan"),
    (30.0, (47, 241, 155), "green"),
    (40.0, (161, 253, 61), "yellow-green"),
    (50.0, (236, 209, 58), "yellow"),
    (60.0, (251, 129, 34), "orange"),
    (70.0, (210, 49, 5), "red"),
    (80.0, (122, 4, 3), "dark red"),
)

PROMPT = (
    "Convert this front-camera RGB video into a synchronized color-coded "
    "metric-depth video. Use one fixed distance scale in every frame: 0.5 m "
    "is dark purple (RGB 48, 18, 59), 10 m is blue (RGB 70, 102, 221), "
    "20 m is cyan (RGB 42, 185, 238), 30 m is green (RGB 47, 241, 155), "
    "40 m is yellow-green (RGB 161, 253, 61), 50 m is yellow "
    "(RGB 236, 209, 58), 60 m is orange (RGB 251, 129, 34), 70 m is red "
    "(RGB 210, 49, 5), and 80 m is dark red (RGB 122, 4, 3). Assign every "
    "depth between these points the intermediate color at the same relative "
    "position along this continuous scale, clamp nearer or farther valid "
    "depths to the endpoint colors, render invalid or non-positive depth as "
    "black, and preserve viewpoint, pixel alignment, frame order, frame "
    "rate, and timing."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_372"
    task_name: str = "tartanground_front_rgb_to_fixed_scale_depth_colormap"
    modality: str = "v2v"
    pipeline_version: str = "0.2.2"
    pipeline_name: str = "task372_tartanground_depth_colormap"
    source_dataset: str = "TartanGround"
    upstream_repository: str = "https://huggingface.co/datasets/theairlabcmu/TartanGround"
    upstream_revision: str = "388faf9c800568cfc6828fa47e063f8369397eb3"
    toolkit_repository: str = "https://github.com/castacks/tartanairpy"
    toolkit_revision: str = "158a6844d782942110967325ca3082f50ab2bfc7"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_372_tartanground_front_rgb_to_fixed_scale_depth_colormap_data-pipeline/"
    )
    expected_environment_count: int = 63
    expected_trajectory_count: int = 878
    expected_archive_count: int = 1_756
    expected_source_bytes: int = 1_478_590_569_559
    width: int = 640
    height: int = 640
    fps: float = 10.0
    minimum_segment_frames: int = 50
    maximum_segment_frames: int = 100
    minimum_depth_m: float = 0.5
    maximum_depth_m: float = 80.0
    colormap: str = "opencv-turbo"
    color_scale_anchors: tuple[tuple[float, tuple[int, int, int], str], ...] = (
        COLOR_SCALE_ANCHORS
    )
    invalid_color_rgb: tuple[int, int, int] = (0, 0, 0)
    input_crf: int = 16
    target_crf: int = 18
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_preset: str = "medium"
    video_threads: int = 1
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            "Task_372",
            "tartanground_front_rgb_to_fixed_scale_depth_colormap",
            "v2v",
        ):
            raise ValueError("Task 372 identity is frozen")
        if self.prompt != PROMPT or self.prompt.endswith("\n") or "\r" in self.prompt:
            raise ValueError("Task 372 Prompt bytes are frozen")
        if (self.width, self.height, self.fps) != (640, 640, 10.0):
            raise ValueError("Task 372 media geometry/timing is frozen")
        if not 0 < self.minimum_segment_frames <= self.maximum_segment_frames:
            raise ValueError("segment bounds are invalid")
        if (self.minimum_depth_m, self.maximum_depth_m) != (0.5, 80.0):
            raise ValueError("Task 372 fixed metric range is frozen")
        if (
            self.colormap != "opencv-turbo"
            or self.color_scale_anchors != COLOR_SCALE_ANCHORS
            or self.invalid_color_rgb != (0, 0, 0)
        ):
            raise ValueError("Task 372 color semantics are frozen")
        if (
            self.video_codec,
            self.video_pixel_format,
            self.video_threads,
        ) != ("libx264", "yuv420p", 1):
            raise ValueError("Task 372 deterministic video packaging is frozen")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def digest(self) -> str:
        encoded = json.dumps(
            self.manifest_dict(),
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
