"""Frozen Gate A task-wide contract for Task 538."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


PROMPT = (
    "Convert this synchronized stereo RGB video into a dense metric-depth video "
    "for the left-camera view. Use the stereo calibration and baseline supplied "
    "with the input to recover absolute depth in metres from stereo disparity; "
    "do not output relative depth. Preserve temporal alignment, frame count, "
    "frame order, and timing. Render valid left-view depth with one fixed, "
    "monotonic depth-to-color mapping that remains consistent across the entire "
    "clip, so nearer and farther depths remain visually distinguishable. Render "
    "invalid or non-positive depth as black."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_538"
    task_name: str = "stereo_rgb_to_metric_depth_video"
    modality: str = "v2v"
    pipeline_version: str = "0.1.0"
    source_dataset: str = "TartanAir V2"
    upstream_repository: str = "https://huggingface.co/datasets/theairlabcmu/tartanair2"
    upstream_revision: str = "0d2d145e973832742a2aaa04b7d2ebffc8d82817"
    dataset_license: str = "CC-BY-4.0"
    dataset_license_url: str = "https://creativecommons.org/licenses/by/4.0/"
    source_width: int = 640
    source_height: int = 640
    input_width: int = 1280
    input_height: int = 640
    target_width: int = 640
    target_height: int = 640
    fps: float = 10.0
    focal_x_px: float = 320.0
    focal_y_px: float = 320.0
    principal_x_px: float = 320.0
    principal_y_px: float = 320.0
    baseline_m: float = 0.25
    baseline_tolerance_m: float = 0.0001
    minimum_depth_m: float = 0.0
    maximum_depth_m: float = 80.0
    minimum_valid_pixel_fraction: float = 0.95
    minimum_segment_frames: int = 50
    maximum_segment_frames: int = 100
    target_video_codec: str = "libx264rgb"
    target_pixel_format: str = "rgb24"
    target_crf: int = 0
    prompt: str = PROMPT

    @property
    def disparity_numerator_px_m(self) -> float:
        return self.focal_x_px * self.baseline_m

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            "Task_538",
            "stereo_rgb_to_metric_depth_video",
            "v2v",
        ):
            raise ValueError("Task 538 identity is frozen")
        if self.prompt != PROMPT or self.prompt.endswith("\n") or "\r" in self.prompt:
            raise ValueError("Task 538 Prompt bytes are frozen")
        if (
            self.source_width,
            self.source_height,
            self.input_width,
            self.input_height,
            self.target_width,
            self.target_height,
            self.fps,
        ) != (640, 640, 1280, 640, 640, 640, 10.0):
            raise ValueError("Task 538 geometry/timing is frozen")
        if (
            self.focal_x_px,
            self.focal_y_px,
            self.principal_x_px,
            self.principal_y_px,
            self.baseline_m,
        ) != (320.0, 320.0, 320.0, 320.0, 0.25):
            raise ValueError("Task 538 metric stereo calibration is frozen")
        if self.disparity_numerator_px_m != 80.0:
            raise ValueError("Task 538 stereo scale relation drift")
        if (self.minimum_depth_m, self.maximum_depth_m) != (0.0, 80.0):
            raise ValueError("Task 538 metric color range is frozen")
        if not 0.0 < self.minimum_valid_pixel_fraction <= 1.0:
            raise ValueError("invalid depth-validity threshold")
        if not 0 < self.minimum_segment_frames <= self.maximum_segment_frames:
            raise ValueError("invalid segment bounds")
        if (self.target_video_codec, self.target_pixel_format, self.target_crf) != (
            "libx264rgb",
            "rgb24",
            0,
        ):
            raise ValueError("Task 538 lossless Target packaging is frozen")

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
