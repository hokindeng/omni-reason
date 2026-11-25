"""Fail-closed RealMCVSR synchronized source discovery."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from src.config import FRAMES_PER_SAMPLE

FRAME_NAME = re.compile(r"^([0-9]{4})\.png$")
SPLITS = ("train", "valid", "test")


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    sequence: str
    frame_start: int
    frame_end_exclusive: int
    input_frames: tuple[Path, ...]
    reference_frames: tuple[Path, ...]
    target_frames: tuple[Path, ...]

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.split}/{self.sequence}/"
            f"{self.frame_start:04d}-{self.frame_end_exclusive:04d}"
        )


def _sequence_names(root: Path) -> set[str]:
    if not root.is_dir():
        raise ValueError(f"missing source tree: {root}")
    names = {path.name for path in root.iterdir() if path.is_dir()}
    if not names:
        raise ValueError(f"source tree has no sequences: {root}")
    if any(name.startswith(".") or "/" in name for name in names):
        raise ValueError(f"unsafe sequence name under {root}")
    return names


def _frames(root: Path) -> list[Path]:
    frames = sorted(path for path in root.iterdir() if path.is_file())
    if not frames:
        raise ValueError(f"sequence has no frames: {root}")
    numbers: list[int] = []
    for path in frames:
        match = FRAME_NAME.fullmatch(path.name)
        if match is None or path.stat().st_size <= 0:
            raise ValueError(f"invalid frame entry: {path}")
        numbers.append(int(match.group(1)))
    if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
        raise ValueError(f"sequence frames are not contiguous: {root}")
    return frames


def discover_candidates(
    dataset_root: Path,
    *,
    splits: tuple[str, ...] = SPLITS,
    frames_per_sample: int = FRAMES_PER_SAMPLE,
) -> list[Candidate]:
    if frames_per_sample <= 0:
        raise ValueError("frames_per_sample must be positive")
    candidates: list[Candidate] = []
    for split in splits:
        if split not in SPLITS:
            raise ValueError(f"unsupported split: {split}")
        input_root = dataset_root / split / "LRx4" / "UW"
        reference_root = dataset_root / split / "LRx2" / "W"
        target_root = dataset_root / split / "HR" / "UW"
        sequence_sets = {
            "input": _sequence_names(input_root),
            "reference": _sequence_names(reference_root),
            "target": _sequence_names(target_root),
        }
        if not (
            sequence_sets["input"]
            == sequence_sets["reference"]
            == sequence_sets["target"]
        ):
            raise ValueError(f"synchronized sequence set mismatch: {sequence_sets}")
        for sequence in sorted(sequence_sets["input"]):
            input_frames = _frames(input_root / sequence)
            reference_frames = _frames(reference_root / sequence)
            target_frames = _frames(target_root / sequence)
            names = {
                "input": [path.name for path in input_frames],
                "reference": [path.name for path in reference_frames],
                "target": [path.name for path in target_frames],
            }
            if not names["input"] == names["reference"] == names["target"]:
                raise ValueError(
                    f"synchronized frame inventory mismatch: {split}/{sequence}"
                )
            for offset in range(
                0, len(input_frames) - frames_per_sample + 1, frames_per_sample
            ):
                stop = offset + frames_per_sample
                candidates.append(
                    Candidate(
                        ordinal=len(candidates) + 1,
                        split=split,
                        sequence=sequence,
                        frame_start=int(Path(input_frames[offset]).stem),
                        frame_end_exclusive=int(Path(input_frames[stop - 1]).stem) + 1,
                        input_frames=tuple(input_frames[offset:stop]),
                        reference_frames=tuple(reference_frames[offset:stop]),
                        target_frames=tuple(target_frames[offset:stop]),
                    )
                )
    if not candidates:
        raise ValueError("source discovery produced no complete candidate windows")
    return candidates
