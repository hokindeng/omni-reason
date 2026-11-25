"""Frozen task-wide contract for Task 374."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import Any


PROMPT = (
    "Visualize how scene visibility changes over time. For each consecutive frame pair, "
    "use the left panel for source pixels: color pixels that remain visible green "
    "(RGB 64, 200, 64), pixels that become occluded or move out of view red "
    "(RGB 220, 64, 64), and invalid-depth pixels gray (RGB 96, 96, 96). Use the "
    "right panel for destination pixels: color pixels that remain visible green "
    "(RGB 64, 200, 64), newly visible pixels revealed by disocclusion blue "
    "(RGB 64, 160, 240), and invalid-depth pixels gray (RGB 96, 96, 96). Render "
    "both panels of the first target frame in dark gray (RGB 24, 24, 24) to indicate "
    "NO_PREDECESSOR. Preserve the original timeline."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_374"
    task_name: str = "temporal_disocclusion_region_visualization"
    modality: str = "v2v"
    pipeline_name: str = "task374_temporal_disocclusion_region_visualization"
    pipeline_version: str = "0.1.1"
    source_dataset: str = "TartanGround"
    upstream_repository: str = "https://huggingface.co/datasets/theairlabcmu/TartanGround"
    upstream_revision: str = "388faf9c800568cfc6828fa47e063f8369397eb3"
    toolkit_repository: str = "https://github.com/castacks/tartanairpy"
    toolkit_revision: str = "158a6844d782942110967325ca3082f50ab2bfc7"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_374_temporal_disocclusion_region_visualization_data-pipeline/"
    )
    width: int = 640
    height: int = 640
    output_width: int = 1284
    output_height: int = 674
    fps: float = 10.0
    clip_frames: int = 40
    stride: int = 20
    depth_valid_min_m: float = 0.1
    depth_valid_max_m: float = 100.0
    absolute_depth_tolerance_m: float = 0.1
    relative_depth_tolerance: float = 0.01
    depth_temperature_m: float = 0.1
    round_trip_tolerance_px: float = 1.0
    target_codec: str = "libx264"
    target_pixel_format: str = "yuv444p"
    target_crf: int = 0
    video_threads: int = 1
    decoded_palette_tolerance: int = 1
    prompt: str = PROMPT
    prompt_terminal_lf: bool = True
    formal_validation_count: int = 8
    primary_count: int = 10_000
    reserve_count: int = 2_000
    max_attempts: int = 2_001

    def validate(self) -> None:
        if (self.task_id, self.task_name, self.modality) != (
            "Task_374",
            "temporal_disocclusion_region_visualization",
            "v2v",
        ):
            raise ValueError("Task 374 identity is frozen")
        if self.prompt != PROMPT or self.prompt.endswith("\n") or "\r" in self.prompt:
            raise ValueError("Task 374 Prompt content is frozen; the file adds one LF")
        if (
            self.width,
            self.height,
            self.output_width,
            self.output_height,
            self.fps,
            self.clip_frames,
            self.stride,
        ) != (640, 640, 1284, 674, 10.0, 40, 20):
            raise ValueError("Task 374 media/timeline contract drift")
        if (
            self.depth_valid_min_m,
            self.depth_valid_max_m,
            self.round_trip_tolerance_px,
        ) != (0.1, 100.0, 1.0):
            raise ValueError("Task 374 geometry thresholds drift")
        if (
            self.target_codec,
            self.target_pixel_format,
            self.target_crf,
            self.video_threads,
        ) != ("libx264", "yuv444p", 0, 1):
            raise ValueError("Task 374 category-safe encoding contract drift")
        if (self.primary_count, self.reserve_count) != (10_000, 2_000):
            raise ValueError("Task 374 primary/reserve census drift")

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
