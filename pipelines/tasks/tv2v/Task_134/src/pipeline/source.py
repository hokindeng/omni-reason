from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_HEIGHT,
    EXPECTED_TARGET_FRAMES,
    EXPECTED_WIDTH,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_NAME,
    SOURCE_ARCHIVE_SHA256,
    TASK_ID,
    TASK_NAME,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    index: int
    source_id: str
    source_scene_group: str
    member_bytes: int
    member_sha256: str
    width: int
    height: int
    num_frames: int
    frame_rgb_sha256: tuple[str, ...]
    source_sequence_sha256: str
    mean_adjacent_luma_mad: float
    max_adjacent_luma_mad: float
    max_adjacent_luma_mad_boundary: int

    def path(self, raw_root: Path) -> Path:
        return raw_root.joinpath(*PurePosixPath(self.source_id).parts)


@dataclass(frozen=True)
class SourceInventory:
    path: Path
    file_sha256: str
    official_url: str
    total_source_bytes: int
    candidates: tuple[Candidate, ...]

    def selected(
        self,
        *,
        num_samples: int | None,
        sample_indices: tuple[int, ...] | None,
    ) -> tuple[Candidate, ...]:
        if sample_indices is not None:
            return tuple(self.candidates[index] for index in sorted(sample_indices))
        if num_samples is not None:
            return self.candidates[:num_samples]
        return self.candidates


def _require_digest(value: Any, field: str) -> str:
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    try:
        bytes.fromhex(value)
    except ValueError as error:
        raise ValueError(f"{field} must be a SHA-256 hex digest") from error
    if value != value.lower():
        raise ValueError(f"{field} must be lowercase")
    return value


def load_source_inventory(path: Path) -> SourceInventory:
    path = Path(path)
    raw = path.read_bytes()
    data = json.loads(raw)
    if set(data) != {
        "schema_version",
        "task",
        "source_archive",
        "candidate_order",
        "candidate_count",
        "total_source_bytes",
        "candidates",
    }:
        raise ValueError("source inventory has unexpected fields")
    if data["schema_version"] != "task134-source-inventory/1":
        raise ValueError("source inventory schema is not task134-source-inventory/1")
    if data["task"] != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source inventory task identity mismatch")
    archive = data["source_archive"]
    if set(archive) != {"name", "bytes", "sha256", "official_url"}:
        raise ValueError("source archive record has unexpected fields")
    if (
        archive["name"] != SOURCE_ARCHIVE_NAME
        or archive["bytes"] != SOURCE_ARCHIVE_BYTES
        or archive["sha256"] != SOURCE_ARCHIVE_SHA256
        or not isinstance(archive["official_url"], str)
        or not archive["official_url"].startswith("https://")
    ):
        raise ValueError("source archive identity differs from the audited release")
    if data["candidate_order"] != "source_id UTF-8 byte order":
        raise ValueError("source inventory ordering rule mismatch")
    if data["candidate_count"] != EXPECTED_CANDIDATES:
        raise ValueError("source inventory candidate count mismatch")
    if not isinstance(data["candidates"], list):
        raise ValueError("source inventory candidates must be a list")

    candidates: list[Candidate] = []
    for expected_index, item in enumerate(data["candidates"]):
        if set(item) != {
            "index",
            "source_id",
            "source_scene_group",
            "member_bytes",
            "member_sha256",
            "width",
            "height",
            "num_frames",
            "frame_rgb_sha256",
            "source_sequence_sha256",
            "mean_adjacent_luma_mad",
            "max_adjacent_luma_mad",
            "max_adjacent_luma_mad_boundary",
        }:
            raise ValueError(f"candidate {expected_index} has unexpected fields")
        source_id = item["source_id"]
        source_path = PurePosixPath(source_id)
        if (
            not isinstance(source_id, str)
            or source_path.is_absolute()
            or ".." in source_path.parts
            or len(source_path.parts) != 3
            or source_path.parts[0] != "encoded_train"
            or source_path.suffix != ".mp4"
        ):
            raise ValueError(f"candidate {expected_index} source_id is unsafe")
        frame_hashes = tuple(item["frame_rgb_sha256"])
        if len(frame_hashes) != EXPECTED_TARGET_FRAMES:
            raise ValueError(f"candidate {expected_index} frame digest count mismatch")
        for frame_index, digest in enumerate(frame_hashes):
            _require_digest(digest, f"candidate {expected_index} frame {frame_index}")
        candidate = Candidate(
            index=item["index"],
            source_id=source_id,
            source_scene_group=item["source_scene_group"],
            member_bytes=item["member_bytes"],
            member_sha256=_require_digest(
                item["member_sha256"], f"candidate {expected_index} member_sha256"
            ),
            width=item["width"],
            height=item["height"],
            num_frames=item["num_frames"],
            frame_rgb_sha256=frame_hashes,
            source_sequence_sha256=_require_digest(
                item["source_sequence_sha256"],
                f"candidate {expected_index} source_sequence_sha256",
            ),
            mean_adjacent_luma_mad=float(item["mean_adjacent_luma_mad"]),
            max_adjacent_luma_mad=float(item["max_adjacent_luma_mad"]),
            max_adjacent_luma_mad_boundary=item["max_adjacent_luma_mad_boundary"],
        )
        if candidate.index != expected_index:
            raise ValueError("source inventory candidate indices are not continuous")
        if (
            candidate.width != EXPECTED_WIDTH
            or candidate.height != EXPECTED_HEIGHT
            or candidate.num_frames != EXPECTED_TARGET_FRAMES
            or candidate.member_bytes <= 0
            or not isinstance(candidate.source_scene_group, str)
            or not candidate.source_scene_group
            or not 1 <= candidate.max_adjacent_luma_mad_boundary < EXPECTED_TARGET_FRAMES
        ):
            raise ValueError(f"candidate {expected_index} violates the Task 134 source contract")
        sequence = hashlib.sha256(
            b"".join(bytes.fromhex(digest) for digest in frame_hashes)
        ).hexdigest()
        if sequence != candidate.source_sequence_sha256:
            raise ValueError(f"candidate {expected_index} sequence digest mismatch")
        candidates.append(candidate)

    if len(candidates) != EXPECTED_CANDIDATES:
        raise ValueError("source inventory does not contain all candidates")
    source_ids = [candidate.source_id for candidate in candidates]
    if source_ids != sorted(source_ids, key=lambda value: value.encode("utf-8")):
        raise ValueError("source inventory is not in canonical UTF-8 byte order")
    if len(source_ids) != len(set(source_ids)):
        raise ValueError("source inventory contains duplicate source IDs")
    total_source_bytes = sum(candidate.member_bytes for candidate in candidates)
    if data["total_source_bytes"] != total_source_bytes:
        raise ValueError("source inventory byte total mismatch")
    return SourceInventory(
        path=path,
        file_sha256=hashlib.sha256(raw).hexdigest(),
        official_url=archive["official_url"],
        total_source_bytes=total_source_bytes,
        candidates=tuple(candidates),
    )


def validate_source_file(candidate: Candidate, raw_root: Path) -> Path:
    path = candidate.path(raw_root)
    if not path.is_file():
        raise FileNotFoundError(f"missing source candidate: {path}")
    if path.stat().st_size != candidate.member_bytes:
        raise ValueError(f"source candidate byte size mismatch: {candidate.source_id}")
    if sha256_file(path) != candidate.member_sha256:
        raise ValueError(f"source candidate SHA-256 mismatch: {candidate.source_id}")
    return path
