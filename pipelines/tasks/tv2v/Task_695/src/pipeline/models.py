from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Candidate:
    index: int
    sample_id: str
    participant_id: str
    video_id: str
    mode: str
    primed_frame: int
    interaction_frame: int
    event_id: str
    split: str
    source_uri: str
    source_version_id: str
    gaze_metadata_path: Path
    gaze_metadata_sha256: str

    @classmethod
    def from_dict(cls, value: dict[str, Any], gaze_root: Path) -> "Candidate":
        return cls(
            index=int(value["index"]),
            sample_id=str(value["sample_id"]),
            participant_id=str(value["participant_id"]),
            video_id=str(value["video_id"]),
            mode=str(value["mode"]),
            primed_frame=int(value["primed_frame"]),
            interaction_frame=int(value["interaction_frame"]),
            event_id=str(value["event_id"]),
            split=str(value["split"]),
            source_uri=str(value["source_uri"]),
            source_version_id=str(value["source_version_id"]),
            gaze_metadata_path=gaze_root / str(value["gaze_metadata_member"]),
            gaze_metadata_sha256=str(value["gaze_metadata_sha256"]),
        )
