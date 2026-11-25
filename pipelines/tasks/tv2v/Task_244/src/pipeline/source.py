"""Strict FaceForensics++ split, video, and mask pairing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from .config import (
    EXPECTED_FULL_CANDIDATES,
    EXPECTED_SPLIT_PAIRS,
    METHODS,
    SPLITS,
    TASK_ID,
    TASK_NAME,
)

FILENAME = re.compile(r"^(?P<target>\d{3})_(?P<source>\d{3})\.mp4$")


class SourceFormatError(ValueError):
    """Raised when Raw FaceForensics++ differs from the documented contract."""


@dataclass(frozen=True)
class Candidate:
    """One canonical manipulated-video and official-mask pair."""

    index: int
    sample_id: str
    split: str
    method: str
    target_original_id: str
    source_original_id: str
    video_path: Path
    mask_path: Path
    video_relative_path: str
    mask_relative_path: str

    @property
    def source_sample_id(self) -> str:
        return (
            f"{self.method}/{self.target_original_id}_{self.source_original_id}"
        )


def _split_root(raw_root: Path) -> Path:
    candidates = (raw_root / "dataset" / "splits", raw_root / "splits")
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise SourceFormatError(
        "missing official split manifests; expected dataset/splits or splits"
    )


def _load_split_pairs(
    raw_root: Path, *, require_complete: bool
) -> tuple[dict[str, tuple[tuple[str, str], ...]], dict[tuple[str, str], str]]:
    split_pairs: dict[str, tuple[tuple[str, str], ...]] = {}
    direction_to_split: dict[tuple[str, str], str] = {}
    id_to_split: dict[str, str] = {}
    root = _split_root(raw_root)
    for split in SPLITS:
        path = root / f"{split}.json"
        if not path.is_file():
            raise SourceFormatError(f"missing split manifest: {path}")
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise SourceFormatError(f"invalid split JSON: {path}") from exc
        if not isinstance(payload, list):
            raise SourceFormatError(f"{path}: split manifest must be a list")
        pairs: list[tuple[str, str]] = []
        seen_pairs: set[tuple[str, str]] = set()
        for row_index, row in enumerate(payload):
            if (
                not isinstance(row, list)
                or len(row) != 2
                or not all(
                    isinstance(value, str) and re.fullmatch(r"\d{3}", value)
                    for value in row
                )
            ):
                raise SourceFormatError(
                    f"{path}: row {row_index} must contain two three-digit strings"
                )
            first, second = row
            if first == second:
                raise SourceFormatError(f"{path}: self-pair at row {row_index}")
            unordered = tuple(sorted((first, second)))
            if unordered in seen_pairs:
                raise SourceFormatError(f"{path}: duplicate pair {unordered}")
            seen_pairs.add(unordered)
            for original_id in unordered:
                previous = id_to_split.get(original_id)
                if previous is not None and previous != split:
                    raise SourceFormatError(
                        f"original ID {original_id} appears in {previous} and {split}"
                    )
                if previous == split:
                    raise SourceFormatError(
                        f"original ID {original_id} is reused within split {split}"
                    )
                id_to_split[original_id] = split
            pairs.append((first, second))
            direction_to_split[(first, second)] = split
            direction_to_split[(second, first)] = split
        if require_complete and len(pairs) != EXPECTED_SPLIT_PAIRS[split]:
            raise SourceFormatError(
                f"{path}: expected {EXPECTED_SPLIT_PAIRS[split]} pairs, found {len(pairs)}"
            )
        split_pairs[split] = tuple(pairs)
    return split_pairs, direction_to_split


def _actual_filenames(directory: Path) -> set[str]:
    if not directory.is_dir():
        raise SourceFormatError(f"missing source directory: {directory}")
    filenames: set[str] = set()
    for path in directory.iterdir():
        if not path.is_file():
            raise SourceFormatError(f"unexpected non-file source entry: {path}")
        if FILENAME.fullmatch(path.name) is None:
            raise SourceFormatError(f"unexpected source filename: {path}")
        if path.name in filenames:
            raise SourceFormatError(f"duplicate source filename: {path.name}")
        filenames.add(path.name)
    return filenames


def inspect_source(raw_root: Path, *, require_complete: bool = False) -> list[Candidate]:
    """Return present candidates with indices from the canonical full ordering."""

    root = Path(raw_root).resolve()
    if not root.is_dir():
        raise SourceFormatError(f"Raw root does not exist: {root}")
    split_pairs, direction_to_split = _load_split_pairs(
        root, require_complete=require_complete
    )

    actual_by_method: dict[str, set[str]] = {}
    expected_names = {
        f"{target}_{source}.mp4" for target, source in direction_to_split
    }
    for method in METHODS:
        video_directory = (
            root / "manipulated_sequences" / method / "c23" / "videos"
        )
        mask_directory = (
            root / "manipulated_sequences" / method / "masks" / "videos"
        )
        videos = _actual_filenames(video_directory)
        masks = _actual_filenames(mask_directory)
        if videos != masks:
            missing_masks = sorted(videos - masks)
            orphan_masks = sorted(masks - videos)
            raise SourceFormatError(
                f"{method}: video/mask filename mismatch; "
                f"missing_masks={missing_masks[:5]} orphan_masks={orphan_masks[:5]}"
            )
        unexpected = sorted(videos - expected_names)
        if unexpected:
            raise SourceFormatError(
                f"{method}: filenames absent from official splits: {unexpected[:5]}"
            )
        actual_by_method[method] = videos

    canonical: list[tuple[str, str, str, str]] = []
    for split in SPLITS:
        directions = sorted(
            (
                direction
                for pair in split_pairs[split]
                for direction in (pair, pair[::-1])
            ),
            key=lambda value: (int(value[0]), int(value[1])),
        )
        for target, source in directions:
            for method in METHODS:
                canonical.append((split, target, source, method))

    if require_complete and len(canonical) != EXPECTED_FULL_CANDIDATES:
        raise SourceFormatError(
            f"expected {EXPECTED_FULL_CANDIDATES} canonical candidates, "
            f"derived {len(canonical)}"
        )

    candidates: list[Candidate] = []
    for index, (split, target, source, method) in enumerate(canonical):
        filename = f"{target}_{source}.mp4"
        present = filename in actual_by_method[method]
        if not present:
            if require_complete:
                raise SourceFormatError(f"missing canonical candidate: {method}/{filename}")
            continue
        video_relative = Path(
            "manipulated_sequences", method, "c23", "videos", filename
        )
        mask_relative = Path(
            "manipulated_sequences", method, "masks", "videos", filename
        )
        sample_id = f"{TASK_ID}_{TASK_NAME}_{index + 1:09d}"
        candidates.append(
            Candidate(
                index=index,
                sample_id=sample_id,
                split=split,
                method=method,
                target_original_id=target,
                source_original_id=source,
                video_path=root / video_relative,
                mask_path=root / mask_relative,
                video_relative_path=video_relative.as_posix(),
                mask_relative_path=mask_relative.as_posix(),
            )
        )

    if not candidates:
        raise SourceFormatError("Raw root contains no complete Task 244 candidates")
    if len({candidate.sample_id for candidate in candidates}) != len(candidates):
        raise SourceFormatError("candidate sample IDs are not unique")
    return candidates
