"""Frozen Task 367 identity and rendering configuration."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


PROMPT = (
    "Track every individually annotated visible person through this clip. Return "
    "the same frame-aligned video with each person marked by a persistent track "
    "ID, fixed identity color, visible bounding box, and short recent trajectory "
    "trail, while keeping all non-overlay pixels unchanged."
)


@dataclass(frozen=True)
class PipelineConfig:
    task_id: str = "Task_367"
    task_name: str = "multi_person_identity_and_trajectory_visualization"
    pipeline_version: str = "0.2.0"
    source_dataset: str = "PersonPath22"
    raw_s3_prefix: str = (
        "s3://__OMNI_TV2V_BUCKET__/raw/taxonomy/"
        "Task_367_multi_person_identity_and_trajectory_visualization_data-pipeline/"
    )
    window_length: int = 81
    stride: int = 16
    trail_length: int = 16
    expected_source_videos: int = 236
    expected_source_frames: int = 203_653
    expected_logical_candidates: int = 11_650
    expected_quarantined_videos: int = 1
    expected_quarantined_candidates: int = 54
    expected_zero_visible_candidates: int = 140
    expected_train_candidates: int = 6_748
    expected_test_candidates: int = 4_708
    expected_full_candidates: int = 11_456
    quarantined_video_name: str = "uid_vid_00220.mp4"
    video_codec: str = "libx264"
    video_pixel_format: str = "yuv420p"
    video_threads: int = 1
    video_crf: int = 18
    encoder_preset: str = "medium"
    prompt: str = PROMPT

    def validate(self) -> None:
        if (self.task_id, self.task_name) != (
            "Task_367",
            "multi_person_identity_and_trajectory_visualization",
        ):
            raise ValueError("Task 367 identity is frozen")
        if (self.window_length, self.stride, self.trail_length) != (81, 16, 16):
            raise ValueError("Task 367 temporal and trail parameters are frozen")
        if (
            self.expected_source_videos,
            self.expected_source_frames,
            self.expected_logical_candidates,
            self.expected_quarantined_videos,
            self.expected_quarantined_candidates,
            self.expected_zero_visible_candidates,
            self.expected_train_candidates,
            self.expected_test_candidates,
            self.expected_full_candidates,
        ) != (236, 203_653, 11_650, 1, 54, 140, 6_748, 4_708, 11_456):
            raise ValueError("Task 367 source and candidate census is frozen")
        if self.expected_train_candidates + self.expected_test_candidates != self.expected_full_candidates:
            raise ValueError("Task 367 split counts do not sum to Full")
        if (self.video_codec, self.video_pixel_format, self.video_threads) != (
            "libx264",
            "yuv420p",
            1,
        ):
            raise ValueError("Task 367 media contract is frozen")
        if not 0 <= self.video_crf <= 51:
            raise ValueError("Task 367 CRF is invalid")
        if self.prompt != PROMPT or not self.prompt or self.prompt.endswith("\n"):
            raise ValueError("Task 367 Prompt bytes are frozen without a newline")

    @property
    def sample_prefix(self) -> str:
        return f"{self.task_id}_{self.task_name}"

    def sample_id(self, candidate_index: int) -> str:
        if not isinstance(candidate_index, int) or candidate_index < 0:
            raise ValueError("candidate index must be a non-negative integer")
        return f"{self.sample_prefix}_{candidate_index:09d}"

    def source_sample_id(self, video_name: str, start_frame: int, end_frame: int) -> str:
        self._validate_video_name(video_name)
        if start_frame < 0 or end_frame < start_frame:
            raise ValueError("source frame window is invalid")
        return f"{video_name}#frames={start_frame}-{end_frame}"

    def source_video_uri(self, video_name: str) -> str:
        self._validate_video_name(video_name)
        return f"{self.raw_s3_prefix}videos/{video_name}"

    def annotation_uri(self, modality: str, video_name: str) -> str:
        if modality not in {"visible", "amodal"}:
            raise ValueError("annotation modality must be visible or amodal")
        self._validate_video_name(video_name)
        return (
            f"{self.raw_s3_prefix}annotations/anno_{modality}_2022/"
            f"{video_name}.json"
        )

    def splits_uri(self) -> str:
        return f"{self.raw_s3_prefix}metadata/splits.json"

    @staticmethod
    def _validate_video_name(video_name: str) -> None:
        if not video_name.startswith("uid_vid_") or not video_name.endswith(".mp4"):
            raise ValueError("source video name is not canonical PersonPath22")
        number = video_name.removeprefix("uid_vid_").removesuffix(".mp4")
        if len(number) != 5 or not number.isdigit():
            raise ValueError("source video name is not canonical PersonPath22")

    def manifest_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)


DEFAULT_CONFIG = PipelineConfig()
DEFAULT_CONFIG.validate()
