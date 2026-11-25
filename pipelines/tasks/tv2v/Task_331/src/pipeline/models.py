"""Deterministic Task_331 logical-motion candidate model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from .config import SOURCE_BUCKET, SOURCE_RAW_PREFIX, TASK_ID, TASK_NAME


class CandidateError(ValueError):
    """A source census row cannot define a Task_331 sample."""


def _require_int(value: Any, field: str, *, minimum: int = 0) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise CandidateError(f"{field} must be an integer >= {minimum}")
    return value


def _require_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise CandidateError(f"{field} must be a non-empty string")
    return value


@dataclass(frozen=True)
class Candidate:
    index: int
    logical_motion: str
    raw_key: str
    raw_version_id: str
    raw_size: int
    raw_sha256: str
    fps: float
    frame_count: int
    object_names: tuple[str, str]
    object_asset_ids: tuple[str, str]
    source_contact_eligible: bool

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_uri(self) -> str:
        return f"s3://{SOURCE_BUCKET}/{self.raw_key}?versionId={self.raw_version_id}"

    @property
    def tool_asset_id(self) -> str:
        return self.object_asset_ids[0]

    @property
    def target_asset_id(self) -> str:
        return self.object_asset_ids[1]

    @classmethod
    def from_motion_row(cls, index: int, row: dict[str, Any]) -> Candidate:
        if not isinstance(row, dict):
            raise CandidateError("candidate row must be an object")
        fps = row.get("fps")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or fps <= 0
        ):
            raise CandidateError("fps must be finite and positive")
        frame_count = _require_int(row.get("frame_count"), "frame_count", minimum=1)
        object_names = row.get("object_names")
        object_asset_ids = row.get("object_asset_ids")
        if object_names != ["tool", "target"]:
            raise CandidateError("object_names must be exactly ['tool', 'target']")
        if (
            not isinstance(object_asset_ids, list)
            or len(object_asset_ids) != 2
            or not all(isinstance(value, str) and value for value in object_asset_ids)
        ):
            raise CandidateError("object_asset_ids must identify tool and target")
        raw_sha256 = _require_text(row.get("raw_sha256"), "raw_sha256")
        if len(raw_sha256) != 64 or not set(raw_sha256) <= set("0123456789abcdef"):
            raise CandidateError("raw_sha256 must be a lowercase SHA-256 digest")
        raw_key = _require_text(row.get("raw_key"), "raw_key")
        if not raw_key.startswith(SOURCE_RAW_PREFIX) or not raw_key.endswith(
            "/motion_v1.parquet"
        ):
            raise CandidateError("raw_key must identify a pinned shared Raw motion")
        structural_eligible = row.get("structural_eligible")
        if not isinstance(structural_eligible, bool):
            raise CandidateError("source structural_eligible must be boolean")
        return cls(
            index=_require_int(index, "index"),
            logical_motion=_require_text(row.get("logical_motion"), "logical_motion"),
            raw_key=raw_key,
            raw_version_id=_require_text(
                row.get("raw_version_id"),
                "raw_version_id",
            ),
            raw_size=_require_int(row.get("raw_size"), "raw_size", minimum=1),
            raw_sha256=raw_sha256,
            fps=float(fps),
            frame_count=frame_count,
            object_names=("tool", "target"),
            object_asset_ids=(object_asset_ids[0], object_asset_ids[1]),
            source_contact_eligible=structural_eligible,
        )
