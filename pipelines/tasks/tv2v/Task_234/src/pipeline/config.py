"""Frozen task-wide configuration for Task 234."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


PROMPT_TEMPLATE = (
    'Continue this video. The full clip shows the action: "{action_description}". '
    "Generate the continuation that naturally and physically follows from the given beginning, "
    "keeping the same scene, objects, camera and hands consistent with the input."
)


def normalize_action_description(official_filled_label: str) -> str:
    """Apply exactly trim + first-character lowercase to an official filled label."""
    if not isinstance(official_filled_label, str):
        raise ValueError("official filled label must be a string")
    trimmed = official_filled_label.strip()
    if not trimmed:
        raise ValueError("official filled label must be non-empty after trim")
    return trimmed[:1].lower() + trimmed[1:]


def build_prompt(official_filled_label: str) -> str:
    prompt = PROMPT_TEMPLATE.format(
        action_description=normalize_action_description(official_filled_label)
    )
    if prompt.endswith("\n") or "\r" in prompt:
        raise ValueError("Prompt must use the frozen no-newline byte contract")
    return prompt


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_234"
    task_name: str = "action_conditioned_continuation"
    pipeline_version: str = "1.0.0"
    source_dataset: str = "Something-Something V2"
    source_revision: str = "qualcomm-research-release-2022"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_234_action_conditioned_continuation_data-pipeline/"
    )
    train_count: int = 168_913
    validation_count: int = 24_777
    input_fraction_numerator: int = 2
    input_fraction_denominator: int = 5
    video_codec: str = "libx264"
    video_crf: int = 0
    video_preset: str = "medium"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    prompt_template: str = PROMPT_TEMPLATE

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_234",
            "action_conditioned_continuation",
        ):
            raise ValueError("Task 234 identity is frozen")
        if (self.train_count, self.validation_count) != (168_913, 24_777):
            raise ValueError("SSv2 train/validation counts are frozen")
        if (self.input_fraction_numerator, self.input_fraction_denominator) != (2, 5):
            raise ValueError("Task 234 temporal split is frozen at floor(2N/5)")
        if (
            self.video_codec,
            self.video_crf,
            self.video_pixel_format,
            self.video_threads,
        ) != ("libx264", 0, "yuv420p", 1):
            raise ValueError("Task 234 lossless deterministic output encoding is frozen")
        if self.prompt_template != PROMPT_TEMPLATE or self.prompt_template.endswith("\n"):
            raise ValueError("Prompt template bytes do not match the frozen template")

    def split_frame(self, source_num_frames: int) -> int:
        if not isinstance(source_num_frames, int) or source_num_frames < 2:
            raise ValueError("source video must contain at least two decoded frames")
        split = (
            source_num_frames * self.input_fraction_numerator
        ) // self.input_fraction_denominator
        if split < 1 or source_num_frames - split < 1:
            raise ValueError("source video cannot form non-empty 40/60 clips")
        return split

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
