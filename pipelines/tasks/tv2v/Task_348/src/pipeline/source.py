from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .config import SEQUENCE_FRAMES, TASK_ID, TASK_NAME, WINDOW_FRAMES, WINDOW_STRIDE


@dataclass(frozen=True)
class Candidate:
    index: int
    sequence_id: str
    window_start: int
    split: str
    sequence_root: Path

    @property
    def window_stop(self) -> int:
        return self.window_start + WINDOW_FRAMES

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def stable_key(self) -> str:
        return f"{self.sequence_id}:{self.window_start:02d}-{self.window_stop - 1:02d}"


def _split_map(sequence_ids: list[str]) -> dict[str, str]:
    ranked = sorted(
        sequence_ids, key=lambda value: hashlib.sha256(value.encode()).hexdigest()
    )
    return {
        sequence_id: "train" if rank < 80 else "validation" if rank < 90 else "test"
        for rank, sequence_id in enumerate(ranked)
    }


def _validate_sequence(root: Path) -> None:
    camera = root / "camera" / "front_camera"
    required = [
        camera / "poses.json",
        camera / "timestamps.json",
        camera / "intrinsics.json",
    ]
    for index in range(SEQUENCE_FRAMES):
        stem = f"{index:02d}"
        required.extend(
            (
                camera / f"{stem}.jpg",
                root / "annotations" / "cuboids" / f"{stem}.pkl.gz",
            )
        )
    missing = [
        path for path in required if not path.is_file() or path.stat().st_size == 0
    ]
    if missing:
        preview = ", ".join(str(path.relative_to(root)) for path in missing[:5])
        raise ValueError(f"Incomplete PandaSet sequence {root.name}: {preview}")
    poses = json.loads((camera / "poses.json").read_text(encoding="utf-8"))
    timestamps = json.loads((camera / "timestamps.json").read_text(encoding="utf-8"))
    intrinsics = json.loads((camera / "intrinsics.json").read_text(encoding="utf-8"))
    if len(poses) != SEQUENCE_FRAMES or len(timestamps) != SEQUENCE_FRAMES:
        raise ValueError(
            f"PandaSet sequence {root.name} does not contain 80 camera frames"
        )
    if not all(key in intrinsics for key in ("fx", "fy", "cx", "cy")):
        raise ValueError(f"PandaSet intrinsics are incomplete for sequence {root.name}")


def inventory(
    raw_root: Path, *, validate_sequences: bool = True
) -> tuple[Candidate, ...]:
    dataset_root = raw_root / "pandaset"
    if not dataset_root.is_dir():
        raise ValueError(f"Expected extracted PandaSet root at {dataset_root}")
    roots = sorted(path for path in dataset_root.iterdir() if path.is_dir())
    if len(roots) != 103:
        raise ValueError(f"Expected 103 PandaSet sequences, found {len(roots)}")
    if validate_sequences:
        for root in roots:
            _validate_sequence(root)
    splits = _split_map([root.name for root in roots])
    candidates: list[Candidate] = []
    for root in roots:
        for start in range(0, SEQUENCE_FRAMES - WINDOW_FRAMES + 1, WINDOW_STRIDE):
            candidates.append(
                Candidate(
                    len(candidates) + 1, root.name, start, splits[root.name], root
                )
            )
    if len(candidates) != 1339:
        raise AssertionError("Task 348 candidate census drift")
    return tuple(candidates)
