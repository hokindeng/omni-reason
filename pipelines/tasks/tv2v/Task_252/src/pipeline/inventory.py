"""Frozen official-Waymo source inventory handling."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    EXPECTED_SOURCE_SCENES,
    OFFICIAL_GCS_BUCKET,
    OFFICIAL_GCS_PREFIX,
    SPLIT_SCOPE,
    WAYMO_RELEASE,
)

INVENTORY_SCHEMA = "tv2v-waymo-source-inventory/1"
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    split: str
    object_name: str
    relative_path: str
    size: int
    sha256: str
    segment_id: str

    def local_path(self, raw_root: Path) -> Path:
        path = (raw_root / self.relative_path).resolve()
        root = raw_root.resolve()
        if path != root and root not in path.parents:
            raise ValueError("source inventory path escapes Raw root")
        return path


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def inventory_digest(payload: dict[str, Any]) -> str:
    content = dict(payload)
    content.pop("inventory_sha256", None)
    return hashlib.sha256(_canonical_bytes(content)).hexdigest()


def segment_id_from_object(object_name: str) -> str:
    name = Path(object_name).name
    prefix = "segment-"
    suffix = "_with_camera_labels.tfrecord"
    if not name.startswith(prefix) or not name.endswith(suffix):
        raise ValueError(f"unexpected Waymo segment filename: {name}")
    return name[len(prefix) : -len(suffix)]


def load_inventory(path: Path, *, require_complete_scope: bool = True) -> list[Candidate]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != INVENTORY_SCHEMA:
        raise ValueError("unsupported source inventory schema")
    if payload.get("dataset_release") != WAYMO_RELEASE:
        raise ValueError("source inventory does not bind Waymo Perception v1.4.3")
    if payload.get("official_gcs_bucket") != OFFICIAL_GCS_BUCKET:
        raise ValueError("source inventory official bucket mismatch")
    if payload.get("official_gcs_prefix") != OFFICIAL_GCS_PREFIX:
        raise ValueError("source inventory official prefix mismatch")
    if payload.get("selection") != [
        {"split": split, "first_n": limit} for split, limit in SPLIT_SCOPE
    ]:
        raise ValueError("source inventory selection scope mismatch")
    if payload.get("inventory_sha256") != inventory_digest(payload):
        raise ValueError("source inventory digest mismatch")

    candidates: list[Candidate] = []
    for expected_ordinal, item in enumerate(payload.get("items", [])):
        if item.get("ordinal") != expected_ordinal:
            raise ValueError("source inventory ordinals must be continuous and zero-based")
        object_name = str(item.get("object_name", ""))
        split = str(item.get("split", ""))
        expected_prefix = f"{OFFICIAL_GCS_PREFIX}/{split}/"
        if not object_name.startswith(expected_prefix):
            raise ValueError("source object does not match its declared split")
        relative_path = str(item.get("relative_path", ""))
        expected_relative = str(Path("individual_files") / split / Path(object_name).name)
        if relative_path != expected_relative:
            raise ValueError("source relative path is not canonical")
        size = item.get("size")
        sha256 = str(item.get("sha256", ""))
        if not isinstance(size, int) or size <= 0 or not SHA256_RE.fullmatch(sha256):
            raise ValueError("source item requires positive bytes and lowercase SHA-256")
        segment_id = segment_id_from_object(object_name)
        if item.get("segment_id") != segment_id:
            raise ValueError("source segment ID does not match official object name")
        candidates.append(
            Candidate(
                ordinal=expected_ordinal,
                split=split,
                object_name=object_name,
                relative_path=relative_path,
                size=size,
                sha256=sha256,
                segment_id=segment_id,
            )
        )

    expected_splits = [split for split, _ in SPLIT_SCOPE]
    actual_splits = [candidate.split for candidate in candidates]
    cursor = 0
    for split, limit in SPLIT_SCOPE:
        block = actual_splits[cursor : cursor + limit]
        if require_complete_scope and block != [split] * limit:
            raise ValueError(f"source inventory does not contain first {limit} {split} scenes")
        cursor += len(block) if not require_complete_scope else limit
    if require_complete_scope and len(candidates) != EXPECTED_SOURCE_SCENES:
        raise ValueError(
            "formal source inventory must contain exactly "
            f"{EXPECTED_SOURCE_SCENES} scenes"
        )
    if any(split not in expected_splits for split in actual_splits):
        raise ValueError("source inventory includes a forbidden split")
    if len({candidate.object_name for candidate in candidates}) != len(candidates):
        raise ValueError("duplicate source object in inventory")
    return candidates


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_local_source(candidate: Candidate, raw_root: Path) -> Path:
    path = candidate.local_path(raw_root)
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != candidate.size:
        raise ValueError(f"Raw byte count mismatch: {path}")
    if sha256_file(path) != candidate.sha256:
        raise ValueError(f"Raw SHA-256 mismatch: {path}")
    return path
