"""Deterministic OpenVid stock-subset census for Task 615.

The census reads only local source objects. It never downloads, uploads, or mutates
the source dataset.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    ARCHIVES,
    CENSUS_SCHEMA,
    CSV_BYTES,
    CSV_RELATIVE_PATH,
    CSV_SHA256,
    DATASET_NAME,
    DATASET_REPOSITORY,
    DATASET_REVISION,
    DEFAULT_CONFIG,
    SELECTION_RULE,
    SOURCE_COLLECTIONS,
    PipelineConfig,
)


class CensusError(RuntimeError):
    """Raised when the frozen source/candidate contract does not reproduce."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _safe_member(name: str) -> None:
    value = PurePosixPath(name)
    if (
        not name
        or "\\" in name
        or value.is_absolute()
        or ".." in value.parts
        or value.name != Path(name).name
    ):
        raise CensusError(f"unsafe or non-canonical ZIP member: {name!r}")


def source_collection(member: str) -> str:
    lowered = member.lower()
    matches = [name for name in SOURCE_COLLECTIONS if name in lowered]
    if len(matches) != 1:
        raise CensusError(
            f"cannot assign exactly one stock collection to ZIP member: {member!r}"
        )
    return matches[0]


def _archive_index(
    raw_root: Path,
    *,
    verify_sha256: bool,
) -> tuple[dict[str, dict[str, str]], list[dict[str, Any]]]:
    by_basename: dict[str, dict[str, str]] = {}
    inventory: list[dict[str, Any]] = []
    for archive_name, expected in ARCHIVES.items():
        path = raw_root / archive_name
        if not path.is_file():
            raise CensusError(f"missing archive: {path}")
        observed_bytes = path.stat().st_size
        if observed_bytes != expected["bytes"]:
            raise CensusError(
                f"{archive_name} size mismatch: {observed_bytes} != {expected['bytes']}"
            )
        observed_sha256 = sha256_file(path) if verify_sha256 else None
        if verify_sha256 and observed_sha256 != expected["sha256"]:
            raise CensusError(f"{archive_name} SHA-256 mismatch")
        with zipfile.ZipFile(path) as archive:
            members = sorted(
                info.filename
                for info in archive.infolist()
                if not info.is_dir() and info.filename.lower().endswith(".mp4")
            )
        if len(members) != expected["mp4_count"]:
            raise CensusError(
                f"{archive_name} MP4 count mismatch: {len(members)} != "
                f"{expected['mp4_count']}"
            )
        collections = Counter()
        for member in members:
            _safe_member(member)
            basename = PurePosixPath(member).name
            if basename in by_basename:
                raise CensusError(
                    f"duplicate video basename across archives: {basename}"
                )
            collection = source_collection(member)
            collections[collection] += 1
            by_basename[basename] = {
                "archive": archive_name,
                "member": member,
                "source_collection": collection,
            }
        inventory.append(
            {
                "path": archive_name,
                "bytes": observed_bytes,
                "sha256": observed_sha256 or expected["sha256"],
                "sha256_verified": verify_sha256,
                "mp4_members": len(members),
                "source_collections": dict(sorted(collections.items())),
            }
        )
    return by_basename, inventory


def _float(row: dict[str, str], field: str, row_number: int) -> float:
    try:
        return float(row[field])
    except (KeyError, TypeError, ValueError) as exc:
        raise CensusError(f"CSV row {row_number} has invalid {field!r}") from exc


def _int(row: dict[str, str], field: str, row_number: int) -> int:
    value = _float(row, field, row_number)
    if not value.is_integer():
        raise CensusError(f"CSV row {row_number} has non-integral {field!r}")
    return int(value)


def _read_joined_rows(
    csv_path: Path,
    archive_index: dict[str, dict[str, str]],
    *,
    verify_sha256: bool,
    config: PipelineConfig,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if not csv_path.is_file():
        raise CensusError(f"missing metadata CSV: {csv_path}")
    observed_bytes = csv_path.stat().st_size
    if observed_bytes != CSV_BYTES:
        raise CensusError(f"CSV size mismatch: {observed_bytes} != {CSV_BYTES}")
    observed_sha256 = sha256_file(csv_path) if verify_sha256 else None
    if verify_sha256 and observed_sha256 != CSV_SHA256:
        raise CensusError("CSV SHA-256 mismatch")

    joined: list[dict[str, Any]] = []
    seen: set[str] = set()
    csv_rows = 0
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {
            "video",
            "aesthetic score",
            "temporal consistency score",
            "camera motion",
            "frame",
            "fps",
            "seconds",
        }
        if reader.fieldnames is None or not required.issubset(reader.fieldnames):
            raise CensusError("OpenVid CSV header changed")
        for row_number, row in enumerate(reader, start=2):
            csv_rows += 1
            basename = row.get("video", "")
            source = archive_index.get(basename)
            if source is None:
                continue
            if basename in seen:
                raise CensusError(f"duplicate CSV row for archive member: {basename}")
            seen.add(basename)
            frame_count = _int(row, "frame", row_number)
            fps = _float(row, "fps", row_number)
            seconds = _float(row, "seconds", row_number)
            if (
                frame_count != config.frame_count
                or abs(fps - config.fps) > 1e-9
                or abs(seconds - config.duration_seconds) > 1e-6
            ):
                raise CensusError(
                    f"stock clip media contract changed at CSV row {row_number}: "
                    f"frames={frame_count}, fps={fps}, seconds={seconds}"
                )
            joined.append(
                {
                    **source,
                    "video_basename": basename,
                    "aesthetic_score": _float(row, "aesthetic score", row_number),
                    "temporal_consistency_score": _float(
                        row, "temporal consistency score", row_number
                    ),
                    "camera_motion": row.get("camera motion", "").strip() or "unknown",
                    "frame_count": frame_count,
                    "fps": fps,
                    "seconds": seconds,
                }
            )
    if len(joined) != config.expected_archive_members:
        missing = sorted(set(archive_index) - seen)[:5]
        raise CensusError(
            f"CSV/archive join mismatch: {len(joined)} != "
            f"{config.expected_archive_members}; first missing={missing}"
        )
    return joined, {
        "path": CSV_RELATIVE_PATH,
        "bytes": observed_bytes,
        "sha256": observed_sha256 or CSV_SHA256,
        "sha256_verified": verify_sha256,
        "rows": csv_rows,
    }


def _selection_key(row: dict[str, Any]) -> str:
    identity = f"{row['archive']}\0{row['member']}".encode()
    return hashlib.sha256(identity).hexdigest()


def _counter(rows: Iterable[dict[str, Any]], field: str) -> dict[str, int]:
    return dict(sorted(Counter(str(row[field]) for row in rows).items()))


def build_census(
    raw_root: Path,
    *,
    verify_sha256: bool = False,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    config.validate()
    raw_root = Path(raw_root)
    archive_index, archive_inventory = _archive_index(
        raw_root, verify_sha256=verify_sha256
    )
    joined, csv_inventory = _read_joined_rows(
        raw_root / CSV_RELATIVE_PATH,
        archive_index,
        verify_sha256=verify_sha256,
        config=config,
    )
    eligible = [
        row
        for row in joined
        if row["aesthetic_score"] >= config.minimum_aesthetic_score
        and row["temporal_consistency_score"] >= config.minimum_temporal_consistency
    ]
    for row in eligible:
        row["selection_key"] = _selection_key(row)
    eligible.sort(key=lambda row: row["selection_key"])
    if len(eligible) != config.expected_eligible_candidates:
        raise CensusError(
            f"eligible count mismatch: {len(eligible)} != "
            f"{config.expected_eligible_candidates}"
        )

    primary_source_ranks = config.primary_source_ranks()
    selected_source_ranks = set(primary_source_ranks)
    reserve_source_ranks = [
        source_rank
        for source_rank in range(len(eligible))
        if source_rank not in selected_source_ranks
    ]
    ordered_source_ranks = [*primary_source_ranks, *reserve_source_ranks]
    if len(ordered_source_ranks) != len(eligible):
        raise CensusError("primary/reserve source-rank partition is invalid")

    candidates: list[dict[str, Any]] = []
    for ordinal, source_rank in enumerate(ordered_source_ranks):
        row = eligible[source_rank]
        primary = ordinal < config.primary_count
        candidates.append(
            {
                "ordinal": ordinal,
                "source_rank": source_rank,
                "role": "primary" if primary else "reserve",
                "sample_id": config.sample_id(ordinal) if primary else None,
                "split": config.split_for(ordinal) if primary else "reserve",
                "variant": config.variant_for(ordinal),
                **row,
            }
        )
    primary = candidates[: config.primary_count]
    reserves = candidates[config.primary_count :]
    return {
        "schema": CENSUS_SCHEMA,
        "dataset": {
            "name": DATASET_NAME,
            "repository": DATASET_REPOSITORY,
            "revision": DATASET_REVISION,
        },
        "selection_rule": SELECTION_RULE,
        "source_inventory": {
            "content_sha256_verified": verify_sha256,
            "csv": csv_inventory,
            "archives": archive_inventory,
        },
        "summary": {
            "joined_count": len(joined),
            "eligible_count": len(candidates),
            "primary_count": len(primary),
            "reserve_count": len(reserves),
            "primary_source_replacements": [
                {
                    "sample_ordinal": sample_ordinal,
                    "source_rank": source_rank,
                }
                for sample_ordinal, source_rank in zip(
                    range(config.primary_count),
                    primary_source_ranks,
                    strict=True,
                )
                if sample_ordinal != source_rank
            ],
            "primary_splits": _counter(primary, "split"),
            "primary_variants": _counter(primary, "variant"),
            "primary_collections": _counter(primary, "source_collection"),
            "eligible_collections": _counter(candidates, "source_collection"),
            "eligible_archives": _counter(candidates, "archive"),
        },
        "candidates": candidates,
    }


def write_json_create_only(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    descriptor = os.open(path, flags, 0o644)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(data)
    except Exception:
        path.unlink(missing_ok=True)
        raise
