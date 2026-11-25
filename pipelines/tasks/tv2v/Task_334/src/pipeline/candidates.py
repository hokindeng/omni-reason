"""Deterministic source-camera and target-shot-plan enumeration."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .config import (
    CAMERAS,
    CAMERAS_PER_SCENE,
    CAMERA_CONFIGURATIONS,
    EXPECTED_CANDIDATES,
    NUM_FRAMES,
    SCENES_PER_CONFIGURATION,
)


@dataclass(frozen=True)
class ShotSegment:
    camera: str
    start_frame: int
    end_frame: int

    @property
    def frame_count(self) -> int:
        return self.end_frame - self.start_frame + 1


@dataclass(frozen=True)
class Candidate:
    index: int
    camera_configuration: str
    scene_number: int
    source_camera: str
    segments: tuple[ShotSegment, ...]

    @property
    def scene_name(self) -> str:
        return f"scene{self.scene_number}"

    @property
    def scene_relative_path(self) -> str:
        return f"train/{self.camera_configuration}/{self.scene_name}"

    @property
    def source_id(self) -> str:
        return f"{self.scene_relative_path}/{self.source_camera}"

    @property
    def target_cameras(self) -> tuple[str, ...]:
        return tuple(segment.camera for segment in self.segments)

    @property
    def cut_before_frames(self) -> tuple[int, ...]:
        return tuple(segment.start_frame for segment in self.segments[1:])


def _stable_camera_order(key: str, source_camera: str) -> tuple[str, ...]:
    candidates = [camera for camera in CAMERAS if camera != source_camera]
    return tuple(
        sorted(
            candidates,
            key=lambda camera: hashlib.sha256(
                f"{key}:{camera}".encode("utf-8")
            ).digest(),
        )
    )


def candidate_from_index(index: int) -> Candidate:
    if index < 0 or index >= EXPECTED_CANDIDATES:
        raise ValueError(f"candidate index must be in [0, {EXPECTED_CANDIDATES - 1}]")
    configuration_span = SCENES_PER_CONFIGURATION * CAMERAS_PER_SCENE
    configuration_index, within_configuration = divmod(index, configuration_span)
    scene_zero_based, source_camera_zero_based = divmod(
        within_configuration, CAMERAS_PER_SCENE
    )
    camera_configuration = CAMERA_CONFIGURATIONS[configuration_index]
    scene_number = scene_zero_based + 1
    source_camera = CAMERAS[source_camera_zero_based]
    scene_key = f"{camera_configuration}:scene{scene_number}"
    digest = hashlib.sha256(scene_key.encode("utf-8")).digest()
    ordered_targets = _stable_camera_order(scene_key, source_camera)

    if digest[0] % 3 == 0:
        cut = 34 + digest[1] % 14
        segments = (
            ShotSegment(ordered_targets[0], 0, cut - 1),
            ShotSegment(ordered_targets[1], cut, NUM_FRAMES - 1),
        )
    else:
        first_cut = 22 + digest[1] % 10
        second_cut = 50 + digest[2] % 10
        segments = (
            ShotSegment(ordered_targets[0], 0, first_cut - 1),
            ShotSegment(ordered_targets[1], first_cut, second_cut - 1),
            ShotSegment(ordered_targets[2], second_cut, NUM_FRAMES - 1),
        )

    result = Candidate(
        index=index,
        camera_configuration=camera_configuration,
        scene_number=scene_number,
        source_camera=source_camera,
        segments=segments,
    )
    validate_candidate(result)
    return result


def validate_candidate(candidate: Candidate) -> None:
    if candidate.source_camera in candidate.target_cameras:
        raise ValueError("target shot cameras must exclude the input camera")
    if len(set(candidate.target_cameras)) != len(candidate.target_cameras):
        raise ValueError("target shot cameras must be distinct")
    if len(candidate.segments) not in (2, 3):
        raise ValueError("target must contain exactly two or three shots")
    if candidate.segments[0].start_frame != 0:
        raise ValueError("the target timeline must start at frame zero")
    if candidate.segments[-1].end_frame != NUM_FRAMES - 1:
        raise ValueError("the target timeline must end at frame 80")
    for previous, following in zip(candidate.segments, candidate.segments[1:]):
        if previous.end_frame + 1 != following.start_frame:
            raise ValueError(
                "target shot segments must cover the timeline contiguously"
            )
    if sum(segment.frame_count for segment in candidate.segments) != NUM_FRAMES:
        raise ValueError("target shot plan must cover exactly 81 frames")
    if min(segment.frame_count for segment in candidate.segments) < 18:
        raise ValueError("every target shot must hold for at least 18 frames")


def selected_candidates(
    *, num_samples: int | None, candidate_indices: tuple[int, ...] | None
) -> tuple[Candidate, ...]:
    if num_samples is not None and candidate_indices is not None:
        raise ValueError("num_samples and candidate_indices are mutually exclusive")
    if num_samples is not None:
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if num_samples > EXPECTED_CANDIDATES:
            raise ValueError("num_samples exceeds the deterministic candidate count")
        indices = tuple(range(num_samples))
    elif candidate_indices is not None:
        if not candidate_indices or len(set(candidate_indices)) != len(
            candidate_indices
        ):
            raise ValueError("candidate_indices must be non-empty and unique")
        indices = candidate_indices
    else:
        indices = tuple(range(EXPECTED_CANDIDATES))
    return tuple(candidate_from_index(index) for index in indices)
