from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    manifest_index: int
    camera_role: str
    lab: str
    relative_episode_prefix: str
    metadata_key: str
    trajectory_key: str
    video_key: str
    source_uuid: str
    source_task: str
    raw_objects: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class MediaProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    duration: float


@dataclass(frozen=True)
class Split:
    trajectory_length: int
    motion_onset_index: int
    split_frame: int
    input_frames: int
    target_frames: int
