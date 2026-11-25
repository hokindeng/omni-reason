"""Frozen task-wide configuration for Task 194."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


PROMPT = (
    "The yellow box overlaid on this video is an object-tracking result that contains errors: "
    "it may drift away from the target, jump to a wrong object, lag behind, change to a wrong "
    "size, or disappear while the target is still visible. The box is correct at the beginning "
    "of the video. Output the same video with the yellow box corrected so that it tightly follows "
    "the intended target in every frame, and keep everything else in the video unchanged."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_194"
    task_name: str = "tracking_error_correction"
    pipeline_version: str = "1.0.0"
    source_dataset: str = "TrackingNet"
    source_split: str = "train"
    source_fps: float = 30.0
    output_fps: float = 10.0
    output_frames: int = 60
    output_height: int = 512
    source_frames_per_window: int = 180
    source_frame_step: int = 3
    max_windows_per_sequence: int = 2
    anchor_frames: int = 10
    min_corrupted_frames: int = 18
    max_corrupted_frames: int = 42
    corruption_version: str = "tracking-error-corruption/1.0.0"
    style_version: str = "box-style/1.0.0"
    box_color_hex: str = "#F0C808"
    box_color_rgb: tuple[int, int, int] = (240, 200, 8)
    resize_resample: str = "lanczos"
    codec: str = "libx264"
    codec_crf: int = 0
    codec_preset: str = "medium"
    codec_pixel_format: str = "yuv444p"
    codec_color_space: str = "bt709"
    prompt: str = PROMPT

    def validate(self) -> None:
        if self.task_id != "Task_194" or self.task_name != "tracking_error_correction":
            raise ValueError("Task 194 identity is frozen")
        if self.source_fps != 30.0 or self.output_fps != 10.0:
            raise ValueError("source/output FPS contract is frozen at 30/10")
        if self.output_frames != 60 or self.source_frames_per_window != 180:
            raise ValueError(
                "window contract is frozen at 60 output / 180 source frames"
            )
        if self.source_frame_step != 3:
            raise ValueError("30-to-10 FPS mapping must select every third frame")
        if self.anchor_frames != 10:
            raise ValueError("identity anchor must contain exactly 10 output frames")
        if (self.min_corrupted_frames, self.max_corrupted_frames) != (18, 42):
            raise ValueError("corrupted-frame bounds are frozen at 18..42")
        if self.output_height != 512:
            raise ValueError("output height is frozen at 512")
        if self.box_color_hex != "#F0C808" or self.box_color_rgb != (240, 200, 8):
            raise ValueError("box color is frozen at #F0C808")
        if self.prompt != PROMPT or self.prompt.encode("utf-8").endswith(b"\n"):
            raise ValueError("Prompt bytes do not match the frozen no-newline template")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        value = asdict(self)
        value["box_color_rgb"] = list(self.box_color_rgb)
        return value


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
