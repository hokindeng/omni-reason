"""Official Hypersim public-frame catalog and deterministic window construction."""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_COVERED_FRAMES,
    EXPECTED_FULL_WINDOWS,
    EXPECTED_PUBLIC_FRAMES,
    EXPECTED_TAIL_WINDOWS,
    MIN_TAIL_SIZE,
    SPLIT_ORDER,
    WINDOW_SIZE,
)

CATALOG_COLUMNS = (
    "scene_name",
    "camera_name",
    "frame_id",
    "included_in_public_release",
    "exclude_reason",
    "split_partition_name",
)


@dataclass(frozen=True)
class Candidate:
    split: str
    scene: str
    camera: str
    frames: tuple[int, ...]
    run_start: int
    run_end: int

    @property
    def start_frame(self) -> int:
        return self.frames[0]

    @property
    def end_frame(self) -> int:
        return self.frames[-1]

    @property
    def source_id(self) -> str:
        return (
            f"{self.scene}/{self.camera}/"
            f"{self.start_frame:04d}-{self.end_frame:04d}"
        )

    @property
    def is_tail(self) -> bool:
        return len(self.frames) < WINDOW_SIZE


def _public_groups(path: Path) -> dict[tuple[str, str, str], list[int]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Hypersim split catalog not found: {path}")
    groups: dict[tuple[str, str, str], list[int]] = defaultdict(list)
    seen: set[tuple[str, str, int]] = set()
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CATALOG_COLUMNS:
            raise ValueError(f"split catalog columns must be exactly {CATALOG_COLUMNS}")
        for row in reader:
            if row["included_in_public_release"] not in {"True", "False"}:
                raise ValueError("invalid included_in_public_release value")
            if row["included_in_public_release"] != "True":
                continue
            split = row["split_partition_name"]
            if split not in SPLIT_ORDER:
                raise ValueError(f"public frame has unsupported split: {split!r}")
            scene = row["scene_name"]
            camera = row["camera_name"]
            frame = int(row["frame_id"])
            identity = (scene, camera, frame)
            if identity in seen:
                raise ValueError(f"duplicate public frame identity: {identity}")
            seen.add(identity)
            groups[(split, scene, camera)].append(frame)
    for key, frames in groups.items():
        if frames != sorted(frames) or len(frames) != len(set(frames)):
            raise ValueError(f"non-unique or unsorted catalog frames: {key}")
    return groups


def _contiguous_runs(frames: list[int]) -> list[tuple[int, ...]]:
    if not frames:
        return []
    runs: list[list[int]] = [[frames[0]]]
    for frame in frames[1:]:
        if frame != runs[-1][-1] + 1:
            runs.append([])
        runs[-1].append(frame)
    return [tuple(run) for run in runs]


def build_candidates(path: Path) -> tuple[list[Candidate], dict[str, int]]:
    groups = _public_groups(path)
    candidates: list[Candidate] = []
    run_count = 0
    for split in SPLIT_ORDER:
        split_keys = sorted(key for key in groups if key[0] == split)
        for _, scene, camera in split_keys:
            for run in _contiguous_runs(groups[(split, scene, camera)]):
                run_count += 1
                full_count = len(run) // WINDOW_SIZE
                for full_index in range(full_count):
                    start = full_index * WINDOW_SIZE
                    window = run[start : start + WINDOW_SIZE]
                    candidates.append(
                        Candidate(split, scene, camera, window, run[0], run[-1])
                    )
                tail = run[full_count * WINDOW_SIZE :]
                if len(tail) >= MIN_TAIL_SIZE:
                    candidates.append(
                        Candidate(split, scene, camera, tail, run[0], run[-1])
                    )
    public_frames = sum(len(frames) for frames in groups.values())
    covered_frames = sum(len(candidate.frames) for candidate in candidates)
    full_windows = sum(not candidate.is_tail for candidate in candidates)
    stats = {
        "public_frames": public_frames,
        "contiguous_runs": run_count,
        "candidates": len(candidates),
        "covered_frames": covered_frames,
        "excluded_short_residual_frames": public_frames - covered_frames,
        "full_windows": full_windows,
        "tail_windows": len(candidates) - full_windows,
    }
    return candidates, stats


def validate_official_catalog(stats: dict[str, int]) -> None:
    expected = {
        "public_frames": EXPECTED_PUBLIC_FRAMES,
        "contiguous_runs": 1_445,
        "candidates": EXPECTED_CANDIDATES,
        "covered_frames": EXPECTED_COVERED_FRAMES,
        "excluded_short_residual_frames": (
            EXPECTED_PUBLIC_FRAMES - EXPECTED_COVERED_FRAMES
        ),
        "full_windows": EXPECTED_FULL_WINDOWS,
        "tail_windows": EXPECTED_TAIL_WINDOWS,
    }
    if stats != expected:
        raise ValueError(f"catalog does not match approved Hypersim v1 scope: {stats}")
