"""Source census and frozen candidate construction for Task 318."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any, Iterable

from .config import SOURCE_FRAME_COUNT, VARIANTS_PER_SEQUENCE

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
CANDIDATE_SCHEMA = "task318-lens-flare-candidates/1"
RAW_MANIFEST_SCHEMA = "task318-raw-source-manifest/1"
SPLIT_ORDER = {"train": 0, "validation": 1, "test": 2}
HEX_DIGITS = frozenset("0123456789abcdef")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _is_sha256(value: Any) -> bool:
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX_DIGITS


def _safe_relative_path(value: Any) -> bool:
    if not isinstance(value, str) or not value or "\\" in value:
        return False
    path = PurePosixPath(value)
    return not path.is_absolute() and path.as_posix() == value and ".." not in path.parts


def _relative(path: Path, root: Path) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix()


def _image_files(directory: Path) -> list[Path]:
    return sorted(
        path
        for path in directory.iterdir()
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )


def sequence_digest(frames: Iterable[Path], root: Path) -> str:
    digest = hashlib.sha256()
    for path in frames:
        digest.update(_relative(path, root).encode("utf-8"))
        digest.update(b"\0")
        digest.update(sha256_file(path).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class SequenceRecord:
    sequence_id: str
    relative_directory: str
    source_release: str
    split: str
    frame_count: int
    frames_sha256: str


@dataclass(frozen=True)
class FlareRecord:
    relative_path: str
    split: str
    bytes: int
    sha256: str


@dataclass(frozen=True)
class Candidate:
    index: int
    candidate_id: str
    split: str
    sequence_id: str
    sequence_directory: str
    sequence_sha256: str
    source_release: str
    source_archive_uri: str
    source_archive_version_id: str
    flare_path: str
    flare_sha256: str
    flare_archive_uri: str
    flare_archive_version_id: str
    variant: int
    seed: int


def discover_sequences(reds_root: Path) -> list[SequenceRecord]:
    admitted: list[tuple[Path, list[Path]]] = []
    for directory in sorted(path for path in reds_root.rglob("*") if path.is_dir()):
        frames = _image_files(directory)
        if len(frames) == SOURCE_FRAME_COUNT:
            admitted.append((directory, frames))
    if not admitted:
        raise ValueError(f"no {SOURCE_FRAME_COUNT}-frame REDS sequences found: {reds_root}")

    val_directories = [
        directory
        for directory, _ in admitted
        if "val_sharp" in _relative(directory, reds_root).casefold()
    ]
    val_order = {path: index for index, path in enumerate(sorted(val_directories))}
    val_boundary = (len(val_directories) + 1) // 2
    records: list[SequenceRecord] = []
    for directory, frames in admitted:
        relative = _relative(directory, reds_root)
        lower = relative.casefold()
        if "train_sharp" in lower:
            source_release = "train_sharp"
            split = "train"
        elif "val_sharp" in lower:
            source_release = "val_sharp"
            split = "validation" if val_order[directory] < val_boundary else "test"
        else:
            continue
        records.append(
            SequenceRecord(
                sequence_id=f"{source_release}/{directory.name}",
                relative_directory=relative,
                source_release=source_release,
                split=split,
                frame_count=len(frames),
                frames_sha256=sequence_digest(frames, reds_root),
            )
        )
    if not records:
        raise ValueError("REDS root has no train_sharp or val_sharp sequences")
    return sorted(records, key=lambda item: (SPLIT_ORDER[item.split], item.sequence_id))


def flare_split(digest: str) -> str:
    partition = int(digest, 16) % 20
    if partition < 16:
        return "train"
    if partition < 18:
        return "validation"
    return "test"


def discover_flares(flare_root: Path) -> list[FlareRecord]:
    images = sorted(
        path
        for path in flare_root.rglob("*")
        if path.is_file() and path.suffix.casefold() in IMAGE_SUFFIXES
    )
    if not images:
        raise ValueError(f"no flare images found: {flare_root}")
    preferred = [
        path
        for path in images
        if any(
            marker in _relative(path, flare_root).casefold()
            for marker in ("compound_flare", "flare-r", "flare_r", "flarer")
        )
    ]
    admitted = preferred or [
        path
        for path in images
        if not any(
            marker in _relative(path, flare_root).casefold()
            for marker in ("light_source", "mask", "core", "streak")
        )
    ]
    if not admitted:
        raise ValueError("Flare7K++ discovery excluded every image")
    records: list[FlareRecord] = []
    for path in admitted:
        digest = sha256_file(path)
        records.append(
            FlareRecord(
                relative_path=_relative(path, flare_root),
                split=flare_split(digest),
                bytes=path.stat().st_size,
                sha256=digest,
            )
        )
    return records


def _raw_objects(raw_manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if raw_manifest.get("schema") != RAW_MANIFEST_SCHEMA:
        raise ValueError(f"raw manifest schema must be {RAW_MANIFEST_SCHEMA}")
    objects = raw_manifest.get("objects")
    if not isinstance(objects, list):
        raise ValueError("raw manifest objects must be a list")
    by_name = {item.get("logical_name"): item for item in objects}
    required = {"reds_train_sharp", "reds_val_sharp", "flare7kpp"}
    if set(by_name) != required:
        raise ValueError(f"raw manifest must contain exactly {sorted(required)}")
    for logical_name, item in by_name.items():
        if not isinstance(item.get("s3_uri"), str) or not item["s3_uri"].startswith("s3://"):
            raise ValueError(f"Raw object has invalid S3 URI: {logical_name}")
        if not isinstance(item.get("version_id"), str) or not item["version_id"]:
            raise ValueError(f"Raw object has no S3 VersionId: {logical_name}")
        digest = item.get("sha256")
        if not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"Raw object has invalid SHA-256: {logical_name}")
    return by_name


def build_candidates(
    sequences: list[SequenceRecord],
    flares: list[FlareRecord],
    raw_manifest: dict[str, Any],
    raw_manifest_sha256: str,
) -> dict[str, Any]:
    raw = _raw_objects(raw_manifest)
    flares_by_split = {
        split: [item for item in flares if item.split == split]
        for split in ("train", "validation", "test")
    }
    if any(len(items) < VARIANTS_PER_SEQUENCE for items in flares_by_split.values()):
        raise ValueError("each split needs at least four disjoint flare assets")

    candidates: list[Candidate] = []
    for sequence in sequences:
        ranked = sorted(
            flares_by_split[sequence.split],
            key=lambda flare: hashlib.sha256(
                f"{sequence.sequence_id}\0{flare.sha256}".encode("utf-8")
            ).hexdigest(),
        )[:VARIANTS_PER_SEQUENCE]
        release_key = (
            "reds_train_sharp"
            if sequence.source_release == "train_sharp"
            else "reds_val_sharp"
        )
        for variant, flare in enumerate(ranked):
            candidate_id = f"{sequence.sequence_id}/flare-{variant}"
            seed = int.from_bytes(
                hashlib.sha256(candidate_id.encode("utf-8")).digest()[:8], "big"
            )
            candidates.append(
                Candidate(
                    index=-1,
                    candidate_id=candidate_id,
                    split=sequence.split,
                    sequence_id=sequence.sequence_id,
                    sequence_directory=sequence.relative_directory,
                    sequence_sha256=sequence.frames_sha256,
                    source_release=sequence.source_release,
                    source_archive_uri=raw[release_key]["s3_uri"],
                    source_archive_version_id=raw[release_key]["version_id"],
                    flare_path=flare.relative_path,
                    flare_sha256=flare.sha256,
                    flare_archive_uri=raw["flare7kpp"]["s3_uri"],
                    flare_archive_version_id=raw["flare7kpp"]["version_id"],
                    variant=variant,
                    seed=seed,
                )
            )
    ordered = sorted(
        candidates,
        key=lambda item: (SPLIT_ORDER[item.split], item.sequence_id, item.variant),
    )
    normalized = [asdict(Candidate(**{**asdict(item), "index": index})) for index, item in enumerate(ordered)]
    manifest = {
        "schema": CANDIDATE_SCHEMA,
        "raw_manifest_sha256": raw_manifest_sha256,
        "candidate_count": len(normalized),
        "variants_per_sequence": VARIANTS_PER_SEQUENCE,
        "candidates": normalized,
    }
    manifest["manifest_sha256"] = sha256_json(manifest)
    return manifest


def load_candidates(path: Path) -> tuple[list[Candidate], str, str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest.get("schema") != CANDIDATE_SCHEMA:
        raise ValueError(f"candidate manifest schema must be {CANDIDATE_SCHEMA}")
    expected = manifest.get("manifest_sha256")
    without_digest = {key: value for key, value in manifest.items() if key != "manifest_sha256"}
    if not _is_sha256(expected) or expected != sha256_json(without_digest):
        raise ValueError("candidate manifest self-digest mismatch")
    if manifest.get("variants_per_sequence") != VARIANTS_PER_SEQUENCE:
        raise ValueError("candidate manifest variants-per-sequence mismatch")
    candidates = [Candidate(**item) for item in manifest.get("candidates", [])]
    if not candidates:
        raise ValueError("candidate manifest must not be empty")
    if manifest.get("candidate_count") != len(candidates):
        raise ValueError("candidate count mismatch")
    if [item.index for item in candidates] != list(range(len(candidates))):
        raise ValueError("candidate indices are not canonical")
    if len({item.candidate_id for item in candidates}) != len(candidates):
        raise ValueError("candidate IDs must be unique")
    if any(item.split not in SPLIT_ORDER for item in candidates):
        raise ValueError("candidate manifest contains an invalid split")
    if candidates != sorted(
        candidates,
        key=lambda item: (SPLIT_ORDER[item.split], item.sequence_id, item.variant),
    ):
        raise ValueError("candidate manifest ordering is not canonical")
    for candidate in candidates:
        if not _safe_relative_path(candidate.sequence_directory):
            raise ValueError("candidate sequence path is unsafe")
        if not _safe_relative_path(candidate.flare_path):
            raise ValueError("candidate flare path is unsafe")
        if not _is_sha256(candidate.sequence_sha256) or not _is_sha256(
            candidate.flare_sha256
        ):
            raise ValueError("candidate source SHA-256 is invalid")
        if not candidate.source_archive_uri.startswith("s3://") or not (
            candidate.flare_archive_uri.startswith("s3://")
        ):
            raise ValueError("candidate source archive URI is invalid")
        if (
            not candidate.source_archive_version_id
            or not candidate.flare_archive_version_id
        ):
            raise ValueError("candidate source archive VersionId is missing")
        if candidate.variant not in range(VARIANTS_PER_SEQUENCE):
            raise ValueError("candidate variant is outside the frozen range")
    raw_manifest_sha256 = manifest.get("raw_manifest_sha256")
    if not _is_sha256(raw_manifest_sha256):
        raise ValueError("candidate manifest has no Raw manifest SHA-256")
    return candidates, str(expected), raw_manifest_sha256
