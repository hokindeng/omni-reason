"""Frozen task-wide configuration for Task 282."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

PROMPT = (
    "When the labelled action clip begins in this video segment, pause on its "
    "first frame, show a card naming that action, then resume the segment."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_282"
    task_name: str = "action_prediction_overlay"
    pipeline_version: str = "1.4.0"
    source_dataset: str = "EPIC-KITCHENS-100"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/Task_18_cooking_next/EPIC-KITCHENS-100/"
    )
    expected_train_candidates: int = 67_217
    expected_validation_candidates: int = 9_668
    expected_full_candidates: int = 76_885
    expected_test_candidates: int = 0
    expected_train_source_videos: int = 495
    expected_validation_source_videos: int = 138
    expected_full_source_videos: int = 633
    expected_test_source_videos: int = 67
    expected_train_action_clips: int = 67_217
    expected_validation_action_clips: int = 9_668
    expected_full_action_clips: int = 76_885
    expected_test_action_clips: int = 13_092
    manifest_tolerance_seconds: float = 0.05
    freeze_seconds: float = 2.0
    output_fps: int = 16
    input_frames: int = 81
    maximum_retained_clip_frames: int = 40
    output_size: int = 512
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    card_title: str = "Predicted action"
    card_title_font_size: int = 20
    card_action_font_size: int = 34
    card_action_line_height: int = 42
    card_max_width: int = 424
    card_horizontal_padding: int = 24
    card_entrance_frames: int = 8
    card_dwell_frames: int = 18
    card_exit_frames: int = 6
    card_float_pixels: int = 16
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name) != ("Task_282", "action_prediction_overlay"):
            raise ValueError("Task 282 identity is frozen")
        if (
            self.expected_train_candidates,
            self.expected_validation_candidates,
            self.expected_full_candidates,
            self.expected_test_candidates,
        ) != (67_217, 9_668, 76_885, 0):
            raise ValueError("Task 282 candidate census is frozen")
        if self.expected_full_candidates != (
            self.expected_train_candidates + self.expected_validation_candidates
        ):
            raise ValueError("Task 282 Full count does not equal train + validation")
        if (
            self.expected_train_source_videos,
            self.expected_validation_source_videos,
            self.expected_full_source_videos,
            self.expected_test_source_videos,
        ) != (495, 138, 633, 67):
            raise ValueError("Task 282 source-video census is frozen")
        if (
            self.expected_train_action_clips,
            self.expected_validation_action_clips,
            self.expected_full_action_clips,
            self.expected_test_action_clips,
        ) != (67_217, 9_668, 76_885, 13_092):
            raise ValueError("Task 282 action-clip census is frozen")
        if self.expected_full_action_clips != (
            self.expected_train_action_clips + self.expected_validation_action_clips
        ):
            raise ValueError("Task 282 Full action count is inconsistent")
        if self.manifest_tolerance_seconds != 0.05:
            raise ValueError("Task 282 timestamp tolerance is frozen")
        if self.freeze_seconds != 2.0:
            raise ValueError("Task 282 first-frame freeze is frozen at two seconds")
        if (
            self.output_fps,
            self.output_size,
            self.video_codec,
            self.video_pixel_format,
            self.video_threads,
        ) != (16, 512, "libx264", "yuv420p", 1):
            raise ValueError("Task 282 output media contract is frozen")
        if self.card_title != "Predicted action":
            raise ValueError("Task 282 card title is frozen")
        if (
            self.pipeline_version,
            self.input_frames,
            self.maximum_retained_clip_frames,
            self.card_title_font_size,
            self.card_action_font_size,
            self.card_action_line_height,
            self.card_max_width,
            self.card_horizontal_padding,
            self.card_entrance_frames,
            self.card_dwell_frames,
            self.card_exit_frames,
            self.card_float_pixels,
        ) != ("1.4.0", 81, 40, 20, 34, 42, 424, 24, 8, 18, 6, 16):
            raise ValueError(
                "Task 282 Input window, card typography, and animation are frozen"
            )
        if (
            self.card_entrance_frames + self.card_dwell_frames + self.card_exit_frames
            != self.freeze_frames
        ):
            raise ValueError("Task 282 card animation must span the entire hold")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 282 Prompt bytes are frozen without a newline")

    @property
    def freeze_frames(self) -> int:
        return round(self.freeze_seconds * self.output_fps)

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
