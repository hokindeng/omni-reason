"""Frozen Task 370 identity, sampling, and render configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


PROMPT = (
    "Track the cyan-boxed pedestrian through the complete clip. Return the same "
    "61-frame video on the same 640x640 canvas, preserving the source view in the "
    "upper 640x480 area. In every frame, recolor only the selected box by its "
    "annotated full-box height: small in blue for 20-29 px, medium in amber for "
    "30-79 px, and large in magenta for 80 px or more. In the lower panel, draw "
    "the selected pedestrian's complete 61-frame size-band timeline and a white "
    "playhead at the current frame. Do not annotate other pedestrians."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_370"
    task_name: str = "pedestrian_scale_transition_timeline"
    pipeline_version: str = "0.1.0"
    source_dataset: str = "Caltech Pedestrians"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_370_pedestrian_scale_transition_timeline_data-pipeline/"
    )
    window_length: int = 61
    stride: int = 7
    minimum_height: float = 20.0
    maximum_occluded_fraction: float = 0.25
    minimum_secondary_band_frames: int = 8
    expected_source_videos: int = 137
    expected_source_frames: int = 249_884
    expected_train_candidates: int = 6_382
    expected_test_candidates: int = 4_584
    expected_stable_small: int = 1_005
    expected_stable_medium: int = 6_756
    expected_stable_large: int = 1_422
    expected_transition: int = 1_783
    expected_full_candidates: int = 10_966
    source_width: int = 640
    source_height: int = 480
    output_width: int = 640
    output_height: int = 640
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    video_crf: int = 18
    encoder_preset: str = "medium"
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_370",
            "pedestrian_scale_transition_timeline",
        ):
            raise ValueError("Task 370 identity is frozen")
        if (self.window_length, self.stride, self.minimum_secondary_band_frames) != (61, 7, 8):
            raise ValueError("Task 370 temporal contract is frozen")
        if (self.minimum_height, self.maximum_occluded_fraction) != (20.0, 0.25):
            raise ValueError("Task 370 eligibility thresholds are frozen")
        if self.expected_train_candidates + self.expected_test_candidates != self.expected_full_candidates:
            raise ValueError("Task 370 split census does not sum to Full")
        if sum(
            (
                self.expected_stable_small,
                self.expected_stable_medium,
                self.expected_stable_large,
                self.expected_transition,
            )
        ) != self.expected_full_candidates:
            raise ValueError("Task 370 scale-kind census does not sum to Full")
        if (self.source_width, self.source_height, self.output_width, self.output_height) != (640, 480, 640, 640):
            raise ValueError("Task 370 geometry is frozen")
        if (self.video_codec, self.video_pixel_format, self.video_threads) != ("libx264", "yuv420p", 1):
            raise ValueError("Task 370 media contract is frozen")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 370 Prompt bytes are frozen without a newline")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def sample_id(self, candidate_index: int) -> str:
        if not isinstance(candidate_index, int) or candidate_index < 0:
            raise ValueError("candidate index must be a non-negative integer")
        return f"{self.sample_prefix}_{candidate_index:09d}"

    def seq_uri(self, split: str, set_id: str, video_id: str) -> str:
        _validate_source_key(split, set_id, video_id)
        return f"{self.raw_s3_prefix}videos/{split}/{set_id}/{video_id}.seq"

    def annotation_uri(self, split: str, set_id: str, video_id: str) -> str:
        _validate_source_key(split, set_id, video_id)
        return f"{self.raw_s3_prefix}annotations/{split}/{set_id}/{video_id}.vbb"

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


def _validate_source_key(split: str, set_id: str, video_id: str) -> None:
    if split not in {"train", "test"}:
        raise ValueError("split must be train or test")
    if len(set_id) != 5 or not set_id.startswith("set") or not set_id[3:].isdigit():
        raise ValueError("set ID must use setNN")
    if len(video_id) != 4 or not video_id.startswith("V") or not video_id[1:].isdigit():
        raise ValueError("video ID must use VNNN")


def scale_band(height: float) -> str:
    if height < 20:
        raise ValueError("height is below the accepted Task 370 range")
    if height < 30:
        return "small"
    if height < 80:
        return "medium"
    return "large"


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
