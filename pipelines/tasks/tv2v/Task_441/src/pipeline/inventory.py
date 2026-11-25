"""Deterministic inventory for the paired static BurstFlicker-S release."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET_NAME,
    DATASET_VERSION,
    MANUALLY_EXCLUDED_SOURCES,
    ROTATED_VARIANT_INDEX,
    SOURCE_SPLIT,
    WINDOW_LENGTH,
    WINDOW_STARTS,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
EXPECTED_SOURCE_COUNT = 350
EXPECTED_ELIGIBLE_SOURCE_COUNT = 337
EXPECTED_CANDIDATE_COUNT = 1_011


def _natural_key(value: str) -> tuple[object, ...]:
    return tuple(
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", value)
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _images(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        return ()
    return tuple(
        sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
            ),
            key=lambda path: _natural_key(path.name),
        )
    )


def locate_release_root(source_root: Path) -> Path:
    candidates = (
        source_root,
        source_root / "BurstFlicker-S" / "train-resize",
        source_root / "BurstFlicker" / "BurstFlicker-S" / "train-resize",
    )
    matches = [path for path in candidates if (path / "input").is_dir() and (path / "gt").is_dir()]
    if len(matches) != 1:
        raise ValueError(
            "source root must resolve exactly one BurstFlicker-S/train-resize release"
        )
    return matches[0]


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    source_id: str
    input_frames: tuple[Path, ...]
    clean_gt: Path
    window_start: int
    variant_index: int
    orientation: str
    band_axis: str
    source_record_sha256: str
    input_sha256: tuple[str, ...]
    clean_gt_sha256: str

    @property
    def source_sample_id(self) -> str:
        rotation = "r90" if self.orientation == "clockwise_90" else "native"
        return f"{self.source_id}:w{self.window_start:02d}:{rotation}"


@dataclass(frozen=True)
class InventoryResult:
    release_root: Path
    document: dict[str, Any]
    candidates: tuple[Candidate, ...]


def inventory(source_root: Path) -> InventoryResult:
    release_root = locate_release_root(source_root)
    input_root = release_root / "input"
    gt_root = release_root / "gt"
    source_ids = sorted(
        {
            path.name
            for root in (input_root, gt_root)
            for path in root.iterdir()
            if path.is_dir()
        },
        key=_natural_key,
    )

    records: list[dict[str, Any]] = []
    candidate_specs: list[tuple[str, tuple[Path, ...], Path, dict[str, Any]]] = []
    excluded: list[dict[str, Any]] = []
    for source_id in source_ids:
        input_paths = _images(input_root / source_id)
        gt_paths = _images(gt_root / source_id)
        input_files = [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in input_paths
        ]
        gt_files = [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
            for path in gt_paths
        ]
        record = {
            "source_id": source_id,
            "input_files": input_files,
            "gt_files": gt_files,
        }
        record["record_sha256"] = _canonical_digest(record)
        records.append(record)
        reasons = []
        if len(input_paths) < WINDOW_LENGTH + max(WINDOW_STARTS):
            reasons.append(f"input_frame_count={len(input_paths)}<10")
        if not gt_paths:
            reasons.append("clean_gt_missing")
        manual_exclusion = MANUALLY_EXCLUDED_SOURCES.get(source_id)
        if manual_exclusion:
            reasons.append(f"manual_exclusion={manual_exclusion}")
        if reasons:
            excluded.append({"source_id": source_id, "reasons": reasons})
            continue
        candidate_specs.append((source_id, input_paths, gt_paths[0], record))

    candidates: list[Candidate] = []
    for source_id, input_paths, clean_gt, record in candidate_specs:
        input_hash_by_name = {item["name"]: item["sha256"] for item in record["input_files"]}
        clean_gt_sha256 = str(record["gt_files"][0]["sha256"])
        for variant_index, start in enumerate(WINDOW_STARTS):
            frames = input_paths[start : start + WINDOW_LENGTH]
            rotated = variant_index == ROTATED_VARIANT_INDEX
            candidates.append(
                Candidate(
                    ordinal=len(candidates),
                    source_id=source_id,
                    input_frames=frames,
                    clean_gt=clean_gt,
                    window_start=start,
                    variant_index=variant_index,
                    orientation="clockwise_90" if rotated else "native",
                    band_axis="vertical" if rotated else "horizontal",
                    source_record_sha256=str(record["record_sha256"]),
                    input_sha256=tuple(input_hash_by_name[path.name] for path in frames),
                    clean_gt_sha256=clean_gt_sha256,
                )
            )

    document = {
        "schema": "task441-source-inventory/1",
        "dataset": DATASET_NAME,
        "dataset_version": DATASET_VERSION,
        "split": SOURCE_SPLIT,
        "policy": {
            "window_length": WINDOW_LENGTH,
            "window_starts": list(WINDOW_STARTS),
            "clean_target": "first naturally ordered publisher GT frame, repeated",
            "variant_1_transform": (
                "clockwise 90-degree rotation applied equally to Input and Target"
            ),
        },
        "source_count": len(source_ids),
        "eligible_source_count": len(candidate_specs),
        "excluded_count": len(excluded),
        "candidate_count": len(candidates),
        "excluded": excluded,
        "records": records,
    }
    if len(source_ids) != EXPECTED_SOURCE_COUNT:
        raise ValueError(
            f"source population drift: expected {EXPECTED_SOURCE_COUNT}, "
            f"got {len(source_ids)}"
        )
    if len(candidate_specs) != EXPECTED_ELIGIBLE_SOURCE_COUNT:
        raise ValueError(
            f"eligible population drift: expected {EXPECTED_ELIGIBLE_SOURCE_COUNT}, "
            f"got {len(candidate_specs)}"
        )
    if len(candidates) != EXPECTED_CANDIDATE_COUNT:
        raise ValueError(
            f"candidate population drift: expected {EXPECTED_CANDIDATE_COUNT}, "
            f"got {len(candidates)}"
        )
    return InventoryResult(
        release_root=release_root,
        document=document,
        candidates=tuple(candidates),
    )


def inventory_digest(document: dict[str, Any]) -> str:
    return _canonical_digest(document)


def select_ordinals(
    candidate_count: int,
    generation_scope: str,
    ordinals: list[int] | None,
    num_samples: int | None,
) -> tuple[int, ...]:
    if generation_scope == "full":
        if ordinals is not None or num_samples is not None:
            raise ValueError("Full generation forbids subset selection")
        return tuple(range(candidate_count))
    if ordinals is not None:
        selected = tuple(ordinals)
    elif num_samples is not None:
        selected = tuple(range(min(num_samples, candidate_count)))
    else:
        raise ValueError("Validation requires --ordinals or --num-samples")
    if len(set(selected)) != len(selected):
        raise ValueError("candidate ordinals must be unique")
    if any(value < 0 or value >= candidate_count for value in selected):
        raise ValueError("candidate ordinal is out of range")
    return selected
