from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .config import FRAME_COUNT, REPAIRED_SEQUENCE_ID, SOURCE_SPLITS, TASK_ID, TASK_NAME


def _natural_key(value: str) -> tuple[tuple[int, object], ...]:
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part.casefold())
        for part in re.split(r"([0-9]+)", value)
    )


def _visible_files(directory: Path, suffixes: set[str]) -> dict[str, Path]:
    result: dict[str, Path] = {}
    for path in directory.iterdir():
        if (
            not path.is_file()
            or path.name.startswith(".")
            or path.suffix.casefold() not in suffixes
        ):
            continue
        if path.stem in result:
            raise ValueError(f"Duplicate frame stem {path.stem} in {directory}")
        result[path.stem] = path
    return result


def _nearest_valid_window_start(
    aligned_frame_count: int,
    is_valid_frame: Callable[[int], bool],
) -> tuple[int, int]:
    """Return selected and centered starts, preferring the lower start on a tie."""
    if aligned_frame_count < FRAME_COUNT:
        raise ValueError(
            f"Need at least {FRAME_COUNT} aligned frames, got {aligned_frame_count}"
        )
    centered_start = (aligned_frame_count - FRAME_COUNT) // 2
    starts = sorted(
        range(aligned_frame_count - FRAME_COUNT + 1),
        key=lambda start: (abs(start - centered_start), start),
    )
    for start in starts:
        if all(is_valid_frame(index) for index in range(start, start + FRAME_COUNT)):
            return start, centered_start
    raise ValueError(
        f"No {FRAME_COUNT}-frame window contains only documented VSPW labels"
    )


def _mask_has_only_documented_labels(path: Path) -> bool:
    with Image.open(path) as image:
        labels = np.asarray(image)
    if labels.ndim != 2 or labels.dtype != np.uint8:
        raise ValueError(f"Mask is not indexed uint8 single-channel: {path}")
    observed = np.unique(labels)
    return bool(np.all((observed <= 124) | (observed == 255)))


@dataclass(frozen=True)
class FramePair:
    stem: str
    input_path: Path
    mask_path: Path


@dataclass(frozen=True)
class SequenceRecord:
    index: int
    split: str
    split_position: int
    sequence_id: str
    aligned_frame_count: int
    centered_window_start: int
    window_start: int
    frames: tuple[FramePair, ...]

    @property
    def stable_key(self) -> str:
        return f"{self.split}/{self.sequence_id}"

    @property
    def sample_id(self) -> str:
        return f"{TASK_ID}_{TASK_NAME}_{self.index:09d}"

    @property
    def repaired(self) -> bool:
        return self.sequence_id == REPAIRED_SEQUENCE_ID


@dataclass(frozen=True)
class Exclusion:
    split: str
    split_position: int
    sequence_id: str
    reason: str
    detail: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "split_position": self.split_position,
            "sequence_id": self.sequence_id,
            "reason": self.reason,
            "detail": self.detail,
        }


class VSPWSource:
    def __init__(self, raw_root: Path):
        self.root = self._normalize_root(raw_root)

    @staticmethod
    def _normalize_root(raw_root: Path) -> Path:
        raw_root = raw_root.resolve()
        candidates = [raw_root, raw_root / "VSPW_480p"]
        candidates.extend(
            path
            for path in raw_root.glob("*/VSPW_480p")
            if path not in candidates
        )
        valid = [
            path
            for path in candidates
            if (path / "data").is_dir()
            and all((path / f"{split}.txt").is_file() for split in SOURCE_SPLITS)
        ]
        if len(valid) != 1:
            raise ValueError(
                f"Expected exactly one extracted VSPW_480p root below {raw_root}, "
                f"found {len(valid)}"
            )
        return valid[0]

    def _split_ids(self, split: str) -> tuple[str, ...]:
        lines = (self.root / f"{split}.txt").read_text(encoding="utf-8").splitlines()
        ids = tuple(line.strip() for line in lines if line.strip())
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{split}.txt is empty or contains duplicate sequence IDs")
        return ids

    def inventory(self) -> tuple[tuple[SequenceRecord, ...], tuple[Exclusion, ...]]:
        candidates: list[SequenceRecord] = []
        exclusions: list[Exclusion] = []
        seen: set[str] = set()
        for split in SOURCE_SPLITS:
            for split_position, sequence_id in enumerate(self._split_ids(split)):
                if sequence_id in seen:
                    raise ValueError(f"Sequence appears in multiple official splits: {sequence_id}")
                seen.add(sequence_id)
                sequence_root = self.root / "data" / sequence_id
                origin_root = sequence_root / "origin"
                mask_root = sequence_root / "mask"
                if not origin_root.is_dir() or not mask_root.is_dir():
                    exclusions.append(
                        Exclusion(
                            split,
                            split_position,
                            sequence_id,
                            "missing-sequence-directory",
                            "origin/ or mask/ directory is absent",
                        )
                    )
                    continue
                input_by_stem = _visible_files(origin_root, {".jpg", ".jpeg"})
                mask_by_stem = _visible_files(mask_root, {".png"})
                aligned_stems = sorted(
                    (
                        stem
                        for stem in input_by_stem.keys() & mask_by_stem.keys()
                        if input_by_stem[stem].stat().st_size > 0
                        and mask_by_stem[stem].stat().st_size > 0
                    ),
                    key=_natural_key,
                )
                if len(aligned_stems) < FRAME_COUNT:
                    exclusions.append(
                        Exclusion(
                            split,
                            split_position,
                            sequence_id,
                            "insufficient-aligned-frames",
                            f"{len(aligned_stems)} non-empty aligned stems; need {FRAME_COUNT}",
                        )
                    )
                    continue
                valid_by_index: dict[int, bool] = {}

                def is_valid_frame(index: int) -> bool:
                    if index not in valid_by_index:
                        valid_by_index[index] = _mask_has_only_documented_labels(
                            mask_by_stem[aligned_stems[index]]
                        )
                    return valid_by_index[index]

                try:
                    window_start, centered_window_start = _nearest_valid_window_start(
                        len(aligned_stems), is_valid_frame
                    )
                except ValueError as error:
                    raise ValueError(
                        f"Sequence {sequence_id} has no valid selected window: {error}"
                    ) from error
                selected_stems = aligned_stems[
                    window_start : window_start + FRAME_COUNT
                ]
                frames = tuple(
                    FramePair(stem, input_by_stem[stem], mask_by_stem[stem])
                    for stem in selected_stems
                )
                candidates.append(
                    SequenceRecord(
                        index=len(candidates),
                        split=split,
                        split_position=split_position,
                        sequence_id=sequence_id,
                        aligned_frame_count=len(aligned_stems),
                        centered_window_start=centered_window_start,
                        window_start=window_start,
                        frames=frames,
                    )
                )
        data_ids = {
            path.name
            for path in (self.root / "data").iterdir()
            if path.is_dir() and not path.name.startswith(".")
        }
        missing_from_lists = sorted(data_ids - seen, key=_natural_key)
        missing_from_data = sorted(seen - data_ids, key=_natural_key)
        if missing_from_lists or missing_from_data:
            raise ValueError(
                "Official splits and data directories disagree: "
                f"unlisted={missing_from_lists[:5]} missing={missing_from_data[:5]}"
            )
        return tuple(candidates), tuple(exclusions)
