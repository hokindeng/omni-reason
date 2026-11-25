from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .config import (
    CAMERA_NAMES,
    HEADING_REFERENCE_CAMERA,
    SEQUENCE_FRAMES,
    SEMSEG_SEQUENCE_IDS,
    TASK_ID,
    TASK_NAME,
    WINDOW_FRAMES,
    WINDOW_STARTS,
)


@dataclass(frozen=True)
class Candidate:
    index: int
    sequence_id: str
    camera_name: str
    window_start: int
    sequence_root: Path

    @property
    def window_stop(self) -> int:
        return self.window_start + WINDOW_FRAMES

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return (
            f"{self.sequence_id}:{self.camera_name}:"
            f"{self.window_start:02d}-{self.window_stop - 1:02d}"
        )


def _required_frame_paths(
    root: Path, camera_name: str, frame_index: int
) -> tuple[Path, Path, Path]:
    stem = f"{frame_index:02d}"
    return (
        root / "camera" / camera_name / f"{stem}.jpg",
        root / "lidar" / f"{stem}.pkl.gz",
        root / "annotations" / "semseg" / f"{stem}.pkl.gz",
    )


def validate_candidate_source(candidate: Candidate) -> None:
    root = candidate.sequence_root
    if candidate.camera_name not in CAMERA_NAMES:
        raise ValueError(f"Unsupported Task 347 camera: {candidate.camera_name}")
    camera_root = root / "camera" / candidate.camera_name
    heading_root = root / "camera" / HEADING_REFERENCE_CAMERA
    required = [
        camera_root / "poses.json",
        camera_root / "timestamps.json",
        camera_root / "intrinsics.json",
        heading_root / "poses.json",
        heading_root / "timestamps.json",
        root / "lidar" / "poses.json",
        root / "lidar" / "timestamps.json",
        root / "annotations" / "semseg" / "classes.json",
    ]
    for frame_index in range(SEQUENCE_FRAMES):
        required.extend(_required_frame_paths(root, candidate.camera_name, frame_index))
    missing = [
        path for path in required if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        preview = ", ".join(str(path.relative_to(root)) for path in missing[:5])
        raise ValueError(f"Incomplete PandaSet sequence {root.name}: {preview}")
    classes = json.loads(
        (root / "annotations" / "semseg" / "classes.json").read_text(encoding="utf-8")
    )
    expected = {
        "7": "Road",
        "8": "Lane Line Marking",
        "9": "Stop Line Marking",
        "10": "Other Road Marking",
        "11": "Sidewalk",
        "12": "Driveway",
    }
    if any(classes.get(key) != value for key, value in expected.items()):
        raise ValueError(f"PandaSet class ontology drift in sequence {root.name}")


def inventory(raw_root: Path) -> tuple[Candidate, ...]:
    dataset_root = raw_root / "pandaset"
    candidates: list[Candidate] = []
    next_index = 1
    for sequence_id in SEMSEG_SEQUENCE_IDS:
        sequence_root = dataset_root / sequence_id
        for start in WINDOW_STARTS:
            for camera_name in CAMERA_NAMES:
                candidates.append(
                    Candidate(
                        index=next_index,
                        sequence_id=sequence_id,
                        camera_name=camera_name,
                        window_start=start,
                        sequence_root=sequence_root,
                    )
                )
                next_index += 1
    return tuple(candidates)
