"""Strict source and tracked-observation models for Task_356."""

from __future__ import annotations

from dataclasses import dataclass

from .config import RAW_OBJECTS, RAW_URI, TASK_ID, TASK_NAME, VIDEO_ARCHIVE_RELATIVE


class SourceContractError(ValueError):
    """The pinned Action Genome source does not satisfy the frozen contract."""


@dataclass(frozen=True)
class Box:
    """A source-coordinate box represented as x, y, width, height."""

    x: float
    y: float
    width: float
    height: float

    @property
    def area(self) -> float:
        return self.width * self.height

    @property
    def center(self) -> tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    @property
    def xyxy(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.x + self.width, self.y + self.height)


@dataclass(frozen=True)
class ObjectObservation:
    class_name: str
    bbox: Box | None
    visible: bool
    attention: tuple[str, ...]
    spatial: tuple[str, ...]
    contact: tuple[str, ...]

    @property
    def has_relationship(self) -> bool:
        return bool(self.attention or self.spatial or self.contact)


@dataclass(frozen=True)
class FrameAnnotation:
    frame_path: str
    frame_number: int
    objects: tuple[ObjectObservation, ...]
    person_boxes: tuple[Box, ...]


@dataclass(frozen=True)
class Candidate:
    index: int
    video_filename: str
    split: str
    frames: tuple[FrameAnnotation, ...]
    annotation_sha256: str

    @property
    def video_id(self) -> str:
        return self.video_filename.rsplit(".", 1)[0]

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_uri(self) -> str:
        binding = RAW_OBJECTS[VIDEO_ARCHIVE_RELATIVE]
        return (
            f"{RAW_URI}{VIDEO_ARCHIVE_RELATIVE}"
            f"?versionId={binding['version_id']}#{self.video_filename}"
        )


@dataclass(frozen=True)
class TrackedObservation:
    track_id: int
    source: ObjectObservation


@dataclass(frozen=True)
class TrackedFrame:
    source: FrameAnnotation
    objects: tuple[TrackedObservation, ...]
