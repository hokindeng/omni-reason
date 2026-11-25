"""Deterministic Task 297 candidate model."""

import re
from dataclasses import asdict, dataclass
from typing import Any


_INTERNAL_OBJECT_LABELS = {"item", "new track", "object", "track"}
_INTERNAL_OBJECT_PATTERN = re.compile(
    r"^(?:track\b.*|(?:item|new[\s_-]*track|object)"
    r"(?:[\s_-]*\d+)?(?:\s*\([^)]*\))?"
    r"|unknown|unlabelled|unlabeled|unnamed)$",
    flags=re.IGNORECASE,
)
_STATUS_PREFIX_PATTERN = re.compile(
    r"^(?:unknown|unlabelled|unlabeled|unnamed)\s+",
    flags=re.IGNORECASE,
)
_STATUS_SUFFIX_PATTERN = re.compile(
    r"(?:\s+(?:unknown|unlabelled|unlabeled|unnamed)"
    r"|\s*\((?:skipped|unknown|unlabelled|unlabeled|unnamed)\))$",
    flags=re.IGNORECASE,
)
_ACTION_NOTE_SUFFIX_PATTERN = re.compile(
    r"(?:\s+\d+)?\s+(?:picked\s+up|picked\s+from\b.*|placed\b.*)$",
    flags=re.IGNORECASE,
)


def is_internal_object_label(source_name: str) -> bool:
    """Return whether a publisher label is an identifier, not an object noun."""
    normalized = " ".join(source_name.split())
    if not normalized:
        raise ValueError("candidate object name is empty")
    return bool(_INTERNAL_OBJECT_PATTERN.fullmatch(normalized))


def display_object_name(source_name: str) -> str:
    """Return a natural visual label without publisher instance suffixes."""
    normalized = " ".join(source_name.split())
    if not normalized:
        raise ValueError("candidate object name is empty")
    if is_internal_object_label(normalized):
        return "object"
    normalized = _STATUS_PREFIX_PATTERN.sub("", normalized)
    normalized = _STATUS_SUFFIX_PATTERN.sub("", normalized).strip()
    normalized = _ACTION_NOTE_SUFFIX_PATTERN.sub("", normalized).strip()
    if not normalized or is_internal_object_label(normalized):
        return "object"
    normalized = re.sub(r"\b([A-Za-z]{2,})\d+(?=\s)", r"\1", normalized)
    label = re.sub(r"(?<=[A-Za-z])(?:[\s_-]*\d+)+$", "", normalized).rstrip(
        " _-"
    )
    if not label:
        label = normalized
    if label.casefold() in _INTERNAL_OBJECT_LABELS:
        return "object"
    return label


def prompt_object_reference(source_name: str, event_name: str) -> str:
    """Return a natural, source-safe object reference for the Prompt."""
    label = display_object_name(source_name)
    if label != "object":
        return f"the {label}"
    if event_name == "pickup":
        return "the object being picked up"
    if event_name == "placement":
        return "the object being placed"
    raise ValueError(f"unsupported event name: {event_name}")


@dataclass(frozen=True)
class Candidate:
    index: int
    video_id: str
    participant_id: str
    priming_object_id: str
    event_type: str
    event_name: str
    interaction_frame: int
    primed_frame: int
    prime_gap_seconds: float
    association_id: str
    object_name: str
    track_id: str
    endpoint_mask_id: str
    endpoint_bbox: tuple[float, float, float, float]
    endpoint_fixture: str | None
    endpoint_3d_location: tuple[float, float, float]
    gaze_point_3d: tuple[float, float, float]
    window_start_frame: int
    window_end_frame: int
    num_frames: int
    source_video_num_frames: int
    hand_frames_present: int
    left_hand_frames: int
    right_hand_frames: int
    any_hand_frames: int
    hand_contours_member: str
    endpoint_mask_member: str
    source_video_uri: str

    @property
    def sample_id(self) -> str:
        from .config import TASK_ID, TASK_NAME
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.video_id}:{self.event_type}:{self.interaction_frame}:"
            f"{self.endpoint_mask_id}"
        )

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Candidate":
        normalized = dict(value)
        for key in ("endpoint_bbox", "endpoint_3d_location", "gaze_point_3d"):
            normalized[key] = tuple(normalized[key])
        return cls(**normalized)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
