from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EpisodeRecord:
    episode_index: int
    data_file_index: int
    dataset_from_index: int
    dataset_to_index: int
    video_file_index: int
    video_from_timestamp: float
    video_to_timestamp: float
    instruction: str
    length: int
    robotwin_task: str


@dataclass(frozen=True)
class ArmPhaseLandmarks:
    left_close_frame: int | None
    left_release_frame: int | None
    right_close_frame: int | None
    right_release_frame: int | None
    first_close_arm: str | None
    first_release_arm: str | None


@dataclass(frozen=True)
class SplitLandmarks:
    active_arm: str
    motion_onset_frame: int
    visual_motion_onset_frame: int
    split_source_frame: int
    gripper_close_frame: int | None
    gripper_dimension: int | None
    visible_context_frames: int
    visual_motion_peak_ratio: float
    arm_phases: ArmPhaseLandmarks


@dataclass(frozen=True)
class PromptResult:
    prompt: str
    policy: str


@dataclass(frozen=True)
class Candidate:
    accepted_index: int
    episode: EpisodeRecord
    task_index: int
    prompt: str
    prompt_policy: str
    split: SplitLandmarks
    visual_audit: dict
    predicted_target_output_frames: int


@dataclass(frozen=True)
class GenerationSummary:
    inspected_episodes: int
    accepted_candidates_seen: int
    generated_or_reused: tuple[str, ...]
    rejection_counts: dict[str, int]
