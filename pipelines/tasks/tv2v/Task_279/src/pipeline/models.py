"""Frozen local Pilot-1 candidates."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import SAMPLED_FRAME_MAPPING


def _uniform_raw_indices(start: int, stop: int, count: int) -> tuple[int, ...]:
    """Select synchronized source-frame centers on a uniform output timeline."""

    span = stop - start
    if start < 0 or count <= 0 or span < count:
        raise ValueError("source range is too short for uniform visual sampling")
    values = tuple(start + ((2 * index + 1) * span) // (2 * count) for index in range(count))
    if values[0] < start or values[-1] >= stop or len(set(values)) != count:
        raise ValueError("uniform visual sampling is not strictly increasing")
    return values


@dataclass(frozen=True)
class Candidate:
    index: int
    stratum: str
    input_start: int
    split: int
    target_end: int

    @property
    def sample_id(self) -> str:
        return f"Task_279_multiview_state_conditioned_robot_operation_continuation_{self.index:09d}"

    @property
    def input_sampled_indices(self) -> tuple[int, ...]:
        return tuple(range(self.input_start, self.split))

    @property
    def target_sampled_indices(self) -> tuple[int, ...]:
        return tuple(range(self.split, self.target_end))

    @property
    def input_raw_indices(self) -> tuple[int, ...]:
        return tuple(SAMPLED_FRAME_MAPPING[index] for index in self.input_sampled_indices)

    @property
    def target_raw_indices(self) -> tuple[int, ...]:
        return tuple(SAMPLED_FRAME_MAPPING[index] for index in self.target_sampled_indices)

    @property
    def state_raw_index(self) -> int:
        return SAMPLED_FRAME_MAPPING[self.split - 1]

    def inventory_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "stratum": self.stratum,
            "input_sampled_range": [self.input_start, self.split],
            "target_sampled_range": [self.split, self.target_end],
            "input_raw_indices": list(self.input_raw_indices),
            "target_raw_indices": list(self.target_raw_indices),
            "state_raw_index": self.state_raw_index,
        }


@dataclass(frozen=True)
class FormalCandidate:
    """One representative formal candidate with episode-specific frame mapping."""

    index: int
    structural_candidate_id: str
    episode_id: str
    stratum: str
    input_start: int
    split: int
    target_end: int
    input_source_raw_range: tuple[int, int]
    target_source_raw_range: tuple[int, int]
    input_raw_indices: tuple[int, ...]
    target_raw_indices: tuple[int, ...]
    state_raw_index: int
    output_fps: float

    @property
    def sample_id(self) -> str:
        return (
            "Task_279_multiview_state_conditioned_robot_operation_continuation_"
            f"{self.index:09d}"
        )

    @property
    def input_sampled_indices(self) -> tuple[int, ...]:
        return tuple(range(self.input_start, self.split))

    @property
    def target_sampled_indices(self) -> tuple[int, ...]:
        return tuple(range(self.split, self.target_end))

    @classmethod
    def from_structural_record(cls, value: Any) -> FormalCandidate:
        if not isinstance(value, dict):
            raise ValueError("formal candidate must be an object")
        input_range = value.get("input_sampled_range")
        target_range = value.get("target_sampled_range")
        input_raw_range = value.get("input_raw_range")
        target_raw_range = value.get("target_raw_range")
        if (
            not isinstance(input_range, list)
            or len(input_range) != 2
            or not isinstance(target_range, list)
            or len(target_range) != 2
            or input_range[1] != target_range[0]
            or not isinstance(input_raw_range, list)
            or len(input_raw_range) != 2
            or not isinstance(target_raw_range, list)
            or len(target_raw_range) != 2
            or input_raw_range[1] != target_raw_range[0]
        ):
            raise ValueError("formal candidate ranges are invalid")
        candidate = cls(
            index=_non_bool_int(
                value.get("structural_index"), field="structural candidate index"
            ),
            structural_candidate_id=str(value.get("structural_candidate_id") or ""),
            episode_id=str(value.get("episode_id") or ""),
            stratum=str(value.get("stratum") or ""),
            input_start=_non_bool_int(input_range[0], field="input start"),
            split=_non_bool_int(input_range[1], field="candidate split"),
            target_end=_non_bool_int(target_range[1], field="target end"),
            input_source_raw_range=(
                _non_bool_int(input_raw_range[0], field="input raw start"),
                _non_bool_int(input_raw_range[1], field="input raw stop"),
            ),
            target_source_raw_range=(
                _non_bool_int(target_raw_range[0], field="target raw start"),
                _non_bool_int(target_raw_range[1], field="target raw stop"),
            ),
            input_raw_indices=_uniform_raw_indices(
                _non_bool_int(input_raw_range[0], field="input raw start"),
                _non_bool_int(input_raw_range[1], field="input raw stop"),
                90,
            ),
            target_raw_indices=_uniform_raw_indices(
                _non_bool_int(target_raw_range[0], field="target raw start"),
                _non_bool_int(target_raw_range[1], field="target raw stop"),
                150,
            ),
            state_raw_index=_non_bool_int(
                value.get("state_raw_index"), field="state raw index"
            ),
            output_fps=float(value.get("output_fps", 0.0)),
        )
        if (
            not candidate.structural_candidate_id
            or not candidate.episode_id
            or not candidate.stratum
            or len(candidate.input_sampled_indices) != 9
            or len(candidate.target_sampled_indices) != 15
            or not math.isfinite(candidate.output_fps)
            or candidate.output_fps != 30.0
            or len(candidate.input_raw_indices) != 90
            or len(candidate.target_raw_indices) != 150
            or any(
                right <= left
                for left, right in zip(
                    candidate.input_raw_indices, candidate.input_raw_indices[1:]
                )
            )
            or any(
                right <= left
                for left, right in zip(
                    candidate.target_raw_indices, candidate.target_raw_indices[1:]
                )
            )
            or candidate.input_source_raw_range[1]
            != candidate.target_source_raw_range[0]
            or candidate.state_raw_index != candidate.input_source_raw_range[1] - 1
            or not (
                candidate.input_source_raw_range[0]
                <= candidate.input_raw_indices[0]
                <= candidate.input_raw_indices[-1]
                < candidate.input_source_raw_range[1]
                <= candidate.target_raw_indices[0]
                <= candidate.target_raw_indices[-1]
                < candidate.target_source_raw_range[1]
            )
        ):
            raise ValueError("formal candidate identity or mapping is invalid")
        return candidate

    def inventory_record(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "sample_id": self.sample_id,
            "structural_candidate_id": self.structural_candidate_id,
            "episode_id": self.episode_id,
            "stratum": self.stratum,
            "input_sampled_range": [self.input_start, self.split],
            "target_sampled_range": [self.split, self.target_end],
            "input_raw_range": [
                self.input_source_raw_range[0],
                self.input_source_raw_range[1],
            ],
            "target_raw_range": [
                self.target_source_raw_range[0],
                self.target_source_raw_range[1],
            ],
            "input_output_raw_indices": list(self.input_raw_indices),
            "target_output_raw_indices": list(self.target_raw_indices),
            "state_raw_index": self.state_raw_index,
            "output_fps": self.output_fps,
        }


CANDIDATES: tuple[Candidate, ...] = (
    Candidate(0, "action-onset", 0, 9, 17),
    Candidate(1, "approach-to-grasp", 5, 13, 21),
    Candidate(2, "grasp-to-lift", 9, 17, 26),
    Candidate(3, "pick-to-navigation-boundary", 13, 21, 32),
    Candidate(4, "navigation-onset-short", 20, 26, 32),
    Candidate(5, "navigation-to-placement", 48, 54, 66),
    Candidate(6, "placement-to-completion", 52, 58, 66),
)


def validate_candidates() -> None:
    for expected_index, candidate in enumerate(CANDIDATES):
        if candidate.index != expected_index:
            raise ValueError("candidate indexes must be consecutive")
        if not (0 <= candidate.input_start < candidate.split < candidate.target_end <= len(SAMPLED_FRAME_MAPPING)):
            raise ValueError(f"invalid window: {candidate.sample_id}")


validate_candidates()


# Version 1 records source facts only. Privacy approval/exclusion requires a
# future independently evidenced schema; a bare status map is not authority.
FORMAL_PRIVACY_STATUSES = frozenset({"pending"})


def _non_bool_int(value: Any, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{field} must be an integer")
    return value


@dataclass(frozen=True)
class FormalSourcePointer:
    """Pinned upstream Git-LFS payload identity, not an S3 identity."""

    relative_path: str
    sha256: str
    size_bytes: int

    @classmethod
    def from_record(cls, value: Any) -> FormalSourcePointer:
        if not isinstance(value, dict) or set(value) != {
            "relative_path",
            "sha256",
            "size_bytes",
        }:
            raise ValueError("formal source pointer has unexpected fields")
        relative_path = value["relative_path"]
        sha256 = value["sha256"]
        size_bytes = _non_bool_int(
            value["size_bytes"], field="formal source pointer size_bytes"
        )
        if (
            not isinstance(relative_path, str)
            or not relative_path
            or relative_path.startswith("/")
            or ".." in relative_path.split("/")
            or not relative_path.endswith("/data/trajectory.hdf5")
        ):
            raise ValueError("formal source pointer relative_path is invalid")
        if (
            not isinstance(sha256, str)
            or len(sha256) != 64
            or any(character not in "0123456789abcdef" for character in sha256)
        ):
            raise ValueError("formal source pointer SHA-256 is invalid")
        if size_bytes <= 0:
            raise ValueError("formal source pointer size_bytes must be positive")
        return cls(relative_path, sha256, size_bytes)

    def safe_record(self) -> dict[str, Any]:
        return {
            "relative_path": self.relative_path,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }


@dataclass(frozen=True)
class FormalSegment:
    """One official sampled-frame segment with inclusive source bounds."""

    start_frame: int
    end_frame: int
    step_description: str

    @classmethod
    def from_record(cls, value: Any) -> FormalSegment:
        if not isinstance(value, dict) or set(value) != {
            "start_frame",
            "end_frame",
            "step_description",
        }:
            raise ValueError("formal episode segment has unexpected fields")
        start = _non_bool_int(value["start_frame"], field="segment start_frame")
        end = _non_bool_int(value["end_frame"], field="segment end_frame")
        description = value["step_description"]
        if start < 0 or end < start:
            raise ValueError("formal episode segment bounds are invalid")
        if not isinstance(description, str) or not description.strip():
            raise ValueError("formal episode segment description is empty")
        if description != description.strip():
            raise ValueError("formal episode segment description is not trimmed")
        return cls(start, end, description)

    def safe_record(self) -> dict[str, Any]:
        return {
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
            "step_description": self.step_description,
        }


@dataclass(frozen=True)
class FormalEpisodeRecord:
    """Complete per-episode annotation facts plus its pinned source pointer."""

    episode_id: str
    annotation_relative_path: str
    trajectory_length: int
    source_fps: float
    sampled_fps: float
    robot_name: str
    task_name: str
    instruction: str
    sampled_frame_mapping: tuple[int, ...]
    segments: tuple[FormalSegment, ...]
    sidecar_record_sha256: str
    source_pointer: FormalSourcePointer
    privacy_status: str

    @classmethod
    def from_record(cls, value: Any) -> FormalEpisodeRecord:
        expected_fields = {
            "episode_id",
            "annotation_relative_path",
            "trajectory_length",
            "source_fps",
            "sampled_fps",
            "robot_name",
            "task_name",
            "instruction",
            "sampled_frame_mapping",
            "segments",
            "sidecar_record_sha256",
            "source_pointer",
            "privacy_status",
        }
        if not isinstance(value, dict) or set(value) != expected_fields:
            raise ValueError("formal episode record has unexpected fields")
        episode_id = value["episode_id"]
        annotation_relative_path = value["annotation_relative_path"]
        strings = {
            "episode_id": episode_id,
            "annotation_relative_path": annotation_relative_path,
            "robot_name": value["robot_name"],
            "task_name": value["task_name"],
            "instruction": value["instruction"],
        }
        if any(
            not isinstance(item, str) or not item or item != item.strip()
            for item in strings.values()
        ):
            raise ValueError("formal episode strings must be non-empty and trimmed")
        if (
            annotation_relative_path.startswith("/")
            or ".." in annotation_relative_path.split("/")
            or not annotation_relative_path.endswith("/data/trajectory.hdf5")
        ):
            raise ValueError("formal annotation relative path is invalid")
        trajectory_length = _non_bool_int(
            value["trajectory_length"], field="episode trajectory_length"
        )
        if trajectory_length <= 0:
            raise ValueError("formal episode trajectory_length must be positive")
        for field in ("source_fps", "sampled_fps"):
            if (
                isinstance(value[field], bool)
                or not isinstance(value[field], (int, float))
                or not math.isfinite(float(value[field]))
                or float(value[field]) <= 0
            ):
                raise ValueError(f"formal episode {field} must be positive")
        raw_mapping = value["sampled_frame_mapping"]
        if not isinstance(raw_mapping, list) or not raw_mapping:
            raise ValueError("formal sampled-frame mapping must be a non-empty list")
        mapping = tuple(
            _non_bool_int(item, field="sampled-frame mapping value")
            for item in raw_mapping
        )
        if (
            mapping[0] != 0
            or mapping[-1] != trajectory_length - 1
            or any(right <= left for left, right in zip(mapping, mapping[1:]))
        ):
            raise ValueError("formal sampled-frame mapping is not complete and increasing")
        raw_segments = value["segments"]
        if not isinstance(raw_segments, list) or not raw_segments:
            raise ValueError("formal episode segments must be a non-empty list")
        segments = tuple(FormalSegment.from_record(item) for item in raw_segments)
        if any(segment.end_frame >= len(mapping) for segment in segments):
            raise ValueError("formal episode segment is outside the sampled mapping")
        if any(
            right.start_frame <= left.end_frame
            for left, right in zip(segments, segments[1:])
        ):
            raise ValueError("formal episode segments overlap or are out of order")
        digest = value["sidecar_record_sha256"]
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("formal sidecar record SHA-256 is invalid")
        pointer = FormalSourcePointer.from_record(value["source_pointer"])
        if pointer.relative_path != f"data/{annotation_relative_path}":
            raise ValueError("formal source pointer path does not match the annotation")
        privacy_status = value["privacy_status"]
        if privacy_status not in FORMAL_PRIVACY_STATUSES:
            raise ValueError("formal episode privacy_status is unsupported")
        return cls(
            episode_id=episode_id,
            annotation_relative_path=annotation_relative_path,
            trajectory_length=trajectory_length,
            source_fps=float(value["source_fps"]),
            sampled_fps=float(value["sampled_fps"]),
            robot_name=value["robot_name"],
            task_name=value["task_name"],
            instruction=value["instruction"],
            sampled_frame_mapping=mapping,
            segments=segments,
            sidecar_record_sha256=digest,
            source_pointer=pointer,
            privacy_status=privacy_status,
        )

    def safe_record(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "annotation_relative_path": self.annotation_relative_path,
            "trajectory_length": self.trajectory_length,
            "source_fps": self.source_fps,
            "sampled_fps": self.sampled_fps,
            "robot_name": self.robot_name,
            "task_name": self.task_name,
            "instruction": self.instruction,
            "sampled_frame_mapping": list(self.sampled_frame_mapping),
            "segments": [item.safe_record() for item in self.segments],
            "sidecar_record_sha256": self.sidecar_record_sha256,
            "source_pointer": self.source_pointer.safe_record(),
            "privacy_status": self.privacy_status,
        }
