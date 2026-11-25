"""Immutable source and candidate records for Task 249."""

from __future__ import annotations

from dataclasses import dataclass

from .config import RAW_PREFIX, TASK_ID, TASK_NAME


@dataclass(frozen=True)
class StaObject:
    box_xyxy: tuple[float, float, float, float]
    noun_category_id: int
    noun_name: str
    verb_category_id: int
    verb_name: str
    time_to_contact: float


@dataclass(frozen=True)
class Candidate:
    sample_index: int
    split: str
    annotation_uid: str
    video_uid: str
    clip_uid: str
    annotation_frame: int
    clip_frame: int
    frame_width: int
    frame_height: int
    source_fps: float
    obj: StaObject

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.sample_index:09d}"

    @property
    def observation_start_clip_frame(self) -> int:
        from .config import OBSERVATION_FRAMES

        return self.clip_frame - OBSERVATION_FRAMES + 1

    @property
    def source_relative_path(self) -> str:
        return f"clips/{self.clip_uid}.mp4"

    @property
    def source_uri(self) -> str:
        return f"{RAW_PREFIX}{self.source_relative_path}"


@dataclass(frozen=True)
class Exclusion:
    split: str
    annotation_uid: str
    reason: str
