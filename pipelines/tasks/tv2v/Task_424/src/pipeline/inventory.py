from __future__ import annotations

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

from PIL import Image

from .config import (
    PRESENTATION_FPS,
    RAW_PREFIX,
    RAW_TRAIN_VERSION_ID,
    UPSTREAM_TRAIN_BYTES,
    UPSTREAM_TRAIN_SHA256,
)

SUPPORTED_SUFFIXES = {".jpeg", ".jpg", ".png"}
SPLIT_ORDER = {"train": 0, "test": 1}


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


def _sequence_digest(files: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(_sha256(path)))
    return digest.hexdigest()


def _frame_files(directory: Path) -> tuple[Path, ...]:
    if not directory.is_dir():
        return ()
    files = tuple(
        sorted(
            (
                path
                for path in directory.iterdir()
                if path.is_file() and path.suffix.casefold() in SUPPORTED_SUFFIXES
            ),
            key=lambda path: _natural_key(path.name),
        )
    )
    if len({path.name for path in files}) != len(files):
        raise ValueError(f"duplicate frame names in {directory}")
    return files


def _geometry(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return int(image.width), int(image.height)


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    sequence_id: str
    source_id: str
    frame_count: int
    width: int
    height: int
    fps: int
    first_frame: str
    last_frame: str
    snowy_sequence_sha256: str
    clean_sequence_sha256: str


@dataclass(frozen=True)
class Exclusion:
    split: str
    sequence_id: str
    reason: str
    snowy_frame_count: int
    clean_frame_count: int


def locate_release_root(source_root: Path) -> Path:
    candidates = (source_root / "RVSD", source_root)
    for candidate in candidates:
        if any((candidate / split).is_dir() for split in SPLIT_ORDER):
            return candidate
    raise ValueError("cannot locate RVSD train/test release tree")


def inventory(source_root: Path) -> tuple[dict[str, object], list[Candidate]]:
    release_root = locate_release_root(source_root)
    records: list[Candidate] = []
    exclusions: list[Exclusion] = []
    seen_snowy_digests: dict[str, str] = {}

    observed_splits = [
        split for split in SPLIT_ORDER if (release_root / split).is_dir()
    ]
    if not observed_splits:
        raise ValueError("RVSD release contains no train or test split")

    pending: list[tuple[str, str, tuple[Path, ...], tuple[Path, ...]]] = []
    for split in observed_splits:
        split_root = release_root / split
        snowy_root = split_root / "snow"
        clean_root = split_root / "clean"
        if not snowy_root.is_dir() or not clean_root.is_dir():
            raise ValueError(f"missing snow/clean role directory in {split_root}")
        sequence_ids = sorted(
            {
                path.name
                for root in (snowy_root, clean_root)
                for path in root.iterdir()
                if path.is_dir()
            },
            key=_natural_key,
        )
        if not sequence_ids:
            raise ValueError(f"no sequence directories in {split_root}")
        for sequence_id in sequence_ids:
            snowy_files = _frame_files(snowy_root / sequence_id)
            clean_files = _frame_files(clean_root / sequence_id)
            if not snowy_files or not clean_files:
                exclusions.append(
                    Exclusion(
                        split,
                        sequence_id,
                        "missing-or-empty-role",
                        len(snowy_files),
                        len(clean_files),
                    )
                )
                continue
            snowy_names = tuple(path.name for path in snowy_files)
            clean_names = tuple(path.name for path in clean_files)
            if snowy_names != clean_names:
                exclusions.append(
                    Exclusion(
                        split,
                        sequence_id,
                        "frame-name-set-mismatch",
                        len(snowy_files),
                        len(clean_files),
                    )
                )
                continue
            pending.append((split, sequence_id, snowy_files, clean_files))

    for split, sequence_id, snowy_files, clean_files in pending:
        try:
            snowy_geometry = {_geometry(path) for path in snowy_files}
            clean_geometry = {_geometry(path) for path in clean_files}
        except Exception:
            exclusions.append(
                Exclusion(
                    split,
                    sequence_id,
                    "unreadable-frame",
                    len(snowy_files),
                    len(clean_files),
                )
            )
            continue
        if len(snowy_geometry) != 1 or snowy_geometry != clean_geometry:
            exclusions.append(
                Exclusion(
                    split,
                    sequence_id,
                    "geometry-mismatch",
                    len(snowy_files),
                    len(clean_files),
                )
            )
            continue
        width, height = next(iter(snowy_geometry))
        if width % 2 or height % 2:
            exclusions.append(
                Exclusion(
                    split,
                    sequence_id,
                    "odd-geometry-not-yuv420-compatible",
                    len(snowy_files),
                    len(clean_files),
                )
            )
            continue
        snowy_digest = _sequence_digest(snowy_files)
        clean_digest = _sequence_digest(clean_files)
        source_id = f"{split}/{sequence_id}"
        if snowy_digest in seen_snowy_digests:
            exclusions.append(
                Exclusion(
                    split,
                    sequence_id,
                    f"duplicate-snowy-sequence:{seen_snowy_digests[snowy_digest]}",
                    len(snowy_files),
                    len(clean_files),
                )
            )
            continue
        seen_snowy_digests[snowy_digest] = source_id
        if snowy_digest == clean_digest:
            exclusions.append(
                Exclusion(
                    split,
                    sequence_id,
                    "byte-identical-input-target",
                    len(snowy_files),
                    len(clean_files),
                )
            )
            continue
        records.append(
            Candidate(
                ordinal=-1,
                split=split,
                sequence_id=sequence_id,
                source_id=source_id,
                frame_count=len(snowy_files),
                width=width,
                height=height,
                fps=PRESENTATION_FPS,
                first_frame=snowy_files[0].name,
                last_frame=snowy_files[-1].name,
                snowy_sequence_sha256=snowy_digest,
                clean_sequence_sha256=clean_digest,
            )
        )

    records.sort(key=lambda row: (SPLIT_ORDER[row.split], _natural_key(row.sequence_id)))
    candidates = [
        Candidate(
            ordinal=ordinal,
            **{key: value for key, value in asdict(record).items() if key != "ordinal"},
        )
        for ordinal, record in enumerate(records)
    ]
    if not candidates:
        raise ValueError("complete source inventory has no eligible pairs")
    result = {
        "schema_version": "task424-rvsd-source-inventory/1",
        "inventory_scope": "all-locally-acquired-official-splits",
        "release_root": str(release_root),
        "raw_archives": {
            "train": {
                "uri": f"{RAW_PREFIX}/train.zip",
                "version_id": RAW_TRAIN_VERSION_ID,
                "bytes": UPSTREAM_TRAIN_BYTES,
                "sha256": UPSTREAM_TRAIN_SHA256,
            }
        },
        "observed_splits": observed_splits,
        "candidate_count": len(candidates),
        "excluded_count": len(exclusions),
        "frame_pair_count": sum(record.frame_count for record in candidates),
        "candidates": [asdict(record) for record in candidates],
        "exclusions": [asdict(record) for record in exclusions],
    }
    return result, candidates


def canonical_inventory(result: dict[str, object]) -> dict[str, object]:
    """Remove machine-local transport state before hashing or publishing inventory."""
    return {key: value for key, value in result.items() if key != "release_root"}


def inventory_digest(result: dict[str, object]) -> str:
    payload = json.dumps(
        canonical_inventory(result), sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_candidate_ordinals(
    count: int,
    generation_scope: str,
    ordinals: list[int] | None,
    num_samples: int | None,
) -> list[int]:
    if generation_scope not in {"validation", "full"}:
        raise ValueError("generation_scope must be validation or full")
    if generation_scope == "full" and (ordinals is not None or num_samples is not None):
        raise ValueError("Full generation forbids sample caps and sparse selections")
    selected = (
        list(ordinals)
        if ordinals is not None
        else list(range(min(count, num_samples if num_samples is not None else count)))
    )
    if len(selected) != len(set(selected)) or any(
        value < 0 or value >= count for value in selected
    ):
        raise ValueError("candidate ordinals must be unique and in range")
    return selected


def write_inventory(source_root: Path, output_json: Path) -> dict[str, object]:
    result, _ = inventory(source_root)
    published = canonical_inventory(result)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(published, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return published
