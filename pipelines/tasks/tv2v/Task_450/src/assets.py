"""Frozen Objaverse census loading and retained-asset byte verification."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from core.base import sha256_file

from src import config

TASK_ROOT = Path(__file__).resolve().parents[1]
CENSUS_PATH = TASK_ROOT / "source_census.json"
ASSET_INVENTORY_MANIFEST_PATH = TASK_ROOT / "asset_byte_inventory_manifest.json"


@dataclass(frozen=True, slots=True)
class AssetRecord:
    uid: str
    object_path: str
    name: str
    author: str
    author_profile: str
    viewer_url: str
    bytes: int | None = None
    sha256: str | None = None


def load_census() -> dict[str, Any]:
    census = json.loads(CENSUS_PATH.read_text(encoding="utf-8"))
    if census.get("schema") != "task450-objaverse-cc-by-census/2":
        raise ValueError("unexpected source census schema")
    if census.get("dataset_revision") != config.DATASET_REVISION:
        raise ValueError("source census revision differs from task contract")
    if census.get("record_count") != config.EXPECTED_FULL_SAMPLES:
        raise ValueError("source census count differs from task contract")
    if census.get("license_field") != "license" or census.get("license_value") != "by":
        raise ValueError("source census license filter differs from task contract")
    if census.get("ordering") != "uid-utf8-lexicographic":
        raise ValueError("source census ordering differs from task contract")
    shards = census.get("metadata_shards")
    if not isinstance(shards, list) or len(shards) != 160:
        raise ValueError("source census must bind exactly 160 metadata shards")
    return census


def load_asset_inventory_manifest() -> dict[str, Any]:
    manifest = json.loads(
        ASSET_INVENTORY_MANIFEST_PATH.read_text(encoding="utf-8")
    )
    if manifest.get("schema") != "task450-asset-byte-inventory-manifest/1":
        raise ValueError("unexpected asset-byte inventory manifest schema")
    if manifest.get("dataset_revision") != config.DATASET_REVISION:
        raise ValueError("asset-byte inventory revision differs from task contract")
    if manifest.get("record_count") != config.EXPECTED_FULL_SAMPLES:
        raise ValueError("asset-byte inventory count differs from task contract")
    return manifest


def _verify_index_file(root: Path, record: dict[str, Any]) -> Path:
    path = root / record["path"]
    if not path.is_file():
        raise FileNotFoundError(
            f"missing frozen Objaverse index file: {record['path']}"
        )
    if path.stat().st_size != record["bytes"]:
        raise ValueError(f"Objaverse index byte count mismatch: {record['path']}")
    if sha256_file(path) != record["sha256"]:
        raise ValueError(f"Objaverse index SHA-256 mismatch: {record['path']}")
    return path


def _annotation_record(
    uid: str,
    annotation: dict[str, Any],
    object_path: str,
) -> AssetRecord:
    user = annotation.get("user") or {}
    author = user.get("displayName") or user.get("username") or user.get("uid")
    author_profile = user.get("profileUrl") or user.get("uri")
    if not isinstance(author, str) or not author:
        raise ValueError(f"CC-BY object has no creator identity: {uid}")
    if not isinstance(author_profile, str) or not author_profile:
        raise ValueError(f"CC-BY object has no creator profile: {uid}")
    viewer_url = annotation.get("viewerUrl")
    if not isinstance(viewer_url, str) or not viewer_url:
        raise ValueError(f"CC-BY object has no viewer URL: {uid}")
    name = annotation.get("name")
    if not isinstance(name, str) or not name.strip():
        name = uid
    return AssetRecord(
        uid=uid,
        object_path=object_path,
        name=name,
        author=author,
        author_profile=author_profile,
        viewer_url=viewer_url,
    )


@lru_cache(maxsize=2)
def load_population(
    source_root: str,
    asset_inventory_path: str = "",
) -> tuple[AssetRecord, ...]:
    """Load and fully verify the immutable 704,846-object CC-BY census."""
    root = Path(source_root).resolve()
    census = load_census()
    object_paths_path = _verify_index_file(root, census["object_paths"])
    with gzip.open(object_paths_path, "rt", encoding="utf-8") as handle:
        object_paths = json.load(handle)

    records: list[AssetRecord] = []
    seen: set[str] = set()
    for shard_record in census["metadata_shards"]:
        shard_path = _verify_index_file(root, shard_record)
        with gzip.open(shard_path, "rt", encoding="utf-8") as handle:
            annotations = json.load(handle)
        for key, annotation in annotations.items():
            uid = annotation.get("uid", key)
            if uid != key:
                raise ValueError(f"annotation UID/key mismatch: {uid}")
            if annotation.get("license") != "by":
                continue
            if uid in seen:
                raise ValueError(f"duplicate CC-BY UID: {uid}")
            seen.add(uid)
            try:
                object_path = object_paths[uid]
            except KeyError as exc:
                raise ValueError(f"CC-BY UID has no object path: {uid}") from exc
            records.append(_annotation_record(uid, annotation, object_path))
    records.sort(key=lambda item: item.uid.encode("utf-8"))

    if len(records) != config.EXPECTED_FULL_SAMPLES:
        raise ValueError("verified CC-BY population count differs from task contract")
    uid_digest = hashlib.sha256()
    uid_path_digest = hashlib.sha256()
    for record in records:
        uid_digest.update(f"{record.uid}\n".encode())
        uid_path_digest.update(
            f"{record.uid}\t{record.object_path}\n".encode()
        )
    if uid_digest.hexdigest() != census["uid_list_sha256_lf"]:
        raise ValueError("CC-BY UID ordering digest differs from census")
    if (
        uid_path_digest.hexdigest()
        != census["uid_path_inventory_sha256_tsv_lf"]
    ):
        raise ValueError("CC-BY UID/path inventory digest differs from census")
    if not asset_inventory_path:
        return tuple(records)

    manifest = load_asset_inventory_manifest()
    inventory_path = Path(asset_inventory_path)
    artifact = manifest["artifact"]
    if not inventory_path.is_file():
        raise FileNotFoundError("missing frozen asset-byte inventory")
    if inventory_path.stat().st_size != artifact["bytes"]:
        raise ValueError("asset-byte inventory compressed byte count mismatch")
    if sha256_file(inventory_path) != artifact["sha256"]:
        raise ValueError("asset-byte inventory compressed SHA-256 mismatch")
    logical_digest = hashlib.sha256()
    identified: list[AssetRecord] = []
    with gzip.open(inventory_path, "rt", encoding="utf-8", newline="") as handle:
        if handle.readline().rstrip("\n") != artifact["header"]:
            raise ValueError("asset-byte inventory header differs from contract")
        for index, line in enumerate(handle):
            fields = line.rstrip("\n").split("\t")
            if len(fields) != 4:
                raise ValueError("asset-byte inventory row is malformed")
            uid, object_path, byte_text, asset_sha256 = fields
            if index >= len(records):
                raise ValueError("asset-byte inventory has extra rows")
            expected = records[index]
            if uid != expected.uid or object_path != expected.object_path:
                raise ValueError("asset-byte inventory ordering differs from census")
            try:
                asset_bytes = int(byte_text)
            except ValueError as exc:
                raise ValueError("asset-byte inventory has invalid byte count") from exc
            if asset_bytes <= 0 or len(asset_sha256) != 64:
                raise ValueError("asset-byte inventory has invalid byte identity")
            logical_digest.update(line.encode("utf-8"))
            identified.append(
                AssetRecord(
                    uid=expected.uid,
                    object_path=expected.object_path,
                    name=expected.name,
                    author=expected.author,
                    author_profile=expected.author_profile,
                    viewer_url=expected.viewer_url,
                    bytes=asset_bytes,
                    sha256=asset_sha256,
                )
            )
    if len(identified) != len(records):
        raise ValueError("asset-byte inventory does not cover the census")
    if logical_digest.hexdigest() != manifest["logical_sha256_tsv_lf"]:
        raise ValueError("asset-byte inventory logical digest differs from contract")
    if sum(item.bytes or 0 for item in identified) != manifest["payload_bytes"]:
        raise ValueError("asset-byte inventory payload bytes differ from contract")
    return tuple(identified)


def asset_record(
    population: tuple[AssetRecord, ...],
    candidate_index: int,
) -> AssetRecord:
    config.validate_candidate_index(candidate_index)
    return population[candidate_index]


def resolve_asset(
    asset_root: str | Path,
    record: AssetRecord,
) -> tuple[Path, dict[str, Any]]:
    path = Path(asset_root) / Path(record.object_path)
    if not path.is_file():
        raise FileNotFoundError(f"missing retained asset: {record.object_path}")
    if record.bytes is None or record.sha256 is None:
        raise ValueError("asset record has no frozen byte identity")
    if path.stat().st_size != record.bytes:
        raise ValueError(f"retained asset byte count mismatch: {record.uid}")
    observed_sha256 = sha256_file(path)
    if observed_sha256 != record.sha256:
        raise ValueError(f"retained asset SHA-256 mismatch: {record.uid}")
    resolved = {
        "uid": record.uid,
        "object_path": record.object_path,
        "name": record.name,
        "author": record.author,
        "author_profile": record.author_profile,
        "viewer_url": record.viewer_url,
        "license": "by",
        "bytes": record.bytes,
        "sha256": record.sha256,
    }
    return path, resolved


def canonical_raw_uri(record: AssetRecord | dict[str, Any]) -> str:
    census = load_census()
    object_path = (
        record.object_path if isinstance(record, AssetRecord) else record["object_path"]
    )
    return f"{census['raw_prefix']}{object_path}"
