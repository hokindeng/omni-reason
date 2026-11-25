from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    split: str
    recording_id: str
    step_ordinal: int
    step_id: int
    instruction: str
    activity_id: int
    activity_name: str
    person_id: str
    environment_id: str
    has_errors: bool
    error_categories: tuple[str, ...]
    annotation_start_seconds: float
    annotation_end_seconds: float
    window_start_frame: int
    boundary_frame: int
    window_end_frame: int
    source_num_frames: int
    fps_numerator: int
    fps_denominator: int
    source_member: str
    source_uri: str
    source_version_id: str
    source_sha256: str
    source_bytes: int
    source_path: Path

    @property
    def fps(self) -> Fraction:
        return Fraction(self.fps_numerator, self.fps_denominator)

    @classmethod
    def from_dict(cls, value: dict[str, Any], source_root: Path) -> "Candidate":
        member = str(value["source_member"])
        return cls(
            index=int(value["index"]),
            sample_id=str(value["sample_id"]),
            split=str(value["split"]),
            recording_id=str(value["recording_id"]),
            step_ordinal=int(value["step_ordinal"]),
            step_id=int(value["step_id"]),
            instruction=str(value["instruction"]),
            activity_id=int(value["activity_id"]),
            activity_name=str(value["activity_name"]),
            person_id=str(value["person_id"]),
            environment_id=str(value["environment_id"]),
            has_errors=bool(value["has_errors"]),
            error_categories=tuple(str(x) for x in value.get("error_categories", [])),
            annotation_start_seconds=float(value["annotation_start_seconds"]),
            annotation_end_seconds=float(value["annotation_end_seconds"]),
            window_start_frame=int(value["window_start_frame"]),
            boundary_frame=int(value["boundary_frame"]),
            window_end_frame=int(value["window_end_frame"]),
            source_num_frames=int(value["source_num_frames"]),
            fps_numerator=int(value["fps_numerator"]),
            fps_denominator=int(value["fps_denominator"]),
            source_member=member,
            source_uri=str(value["source_uri"]),
            source_version_id=str(value["source_version_id"]),
            source_sha256=str(value["source_sha256"]),
            source_bytes=int(value["source_bytes"]),
            source_path=source_root / member,
        )
