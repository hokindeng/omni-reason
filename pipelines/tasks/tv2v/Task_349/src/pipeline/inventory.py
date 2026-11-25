"""Load the immutable four-family ReCo tar-member inventory."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    BUCKET,
    EXPECTED_RAW_BYTES,
    EXPECTED_RAW_OBJECTS,
    FAMILIES,
    FAMILY_BY_NAME,
    RAW_PREFIX,
    SOURCE_REVISION,
)


def canonical_digest(value: object) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class Archive:
    key: str
    version_id: str
    etag: str
    size: int


@dataclass(frozen=True)
class Member:
    family: str
    archive: Archive
    name: str
    offset_data: int
    size: int
    duplicate_sha256: str | None


@dataclass(frozen=True)
class SourceInventory:
    raw: dict[str, Any]
    archives: tuple[Archive, ...]
    configs: dict[str, dict[str, Any]]
    source_members: dict[tuple[str, str], tuple[Member, ...]]
    target_members: dict[tuple[str, str], tuple[Member, ...]]

    @property
    def digest(self) -> str:
        return str(self.raw["inventory_digest"])

    def config(self, family: str) -> dict[str, Any]:
        try:
            return self.configs[family]
        except KeyError as error:
            raise KeyError(f"inventory lacks {family} config") from error

    def resolve(self, logical_path: str, *, role: str) -> Member:
        path = PurePosixPath(logical_path)
        family = path.parts[0] if path.parts else ""
        if family not in FAMILY_BY_NAME:
            raise KeyError(f"unknown ReCo family in {logical_path}")
        pool = self.source_members if role == "input" else self.target_members
        locations = pool.get((family, path.name))
        if not locations:
            raise KeyError(f"no indexed {role} member for {logical_path}")
        if len(locations) > 1:
            hashes = {item.duplicate_sha256 for item in locations}
            if None in hashes or len(hashes) != 1:
                raise ValueError(
                    f"duplicate physical locations are not content-proven: {logical_path}"
                )
        return locations[0]


def _member_map(
    rows: list[list[Any]], archives: tuple[Archive, ...]
) -> dict[tuple[str, str], tuple[Member, ...]]:
    grouped: dict[tuple[str, str], list[Member]] = {}
    for row in rows:
        if len(row) != 6:
            raise ValueError("inventory member rows must have six fields")
        family, name, archive_index, offset_data, size, duplicate_sha256 = row
        if family not in FAMILY_BY_NAME:
            raise ValueError(f"invalid family in inventory member row: {family!r}")
        archive = archives[int(archive_index)]
        if (
            not isinstance(name, str)
            or PurePosixPath(name).name != name
            or not name.lower().endswith(".mp4")
            or int(offset_data) < 512
            or int(size) <= 0
            or int(offset_data) + int(size) > archive.size
        ):
            raise ValueError(f"invalid inventory member row: {row!r}")
        if duplicate_sha256 is not None and (
            not isinstance(duplicate_sha256, str) or len(duplicate_sha256) != 64
        ):
            raise ValueError("invalid duplicate-member SHA-256")
        grouped.setdefault((family, name), []).append(
            Member(
                family=family,
                archive=archive,
                name=name,
                offset_data=int(offset_data),
                size=int(size),
                duplicate_sha256=duplicate_sha256,
            )
        )
    return {
        identity: tuple(
            sorted(items, key=lambda item: (item.archive.key, item.offset_data))
        )
        for identity, items in grouped.items()
    }


def load_inventory(path: Path) -> SourceInventory:
    body = gzip.decompress(path.read_bytes())
    value = json.loads(body)
    if value.get("schema_version") != "task349-reco-source-inventory/1":
        raise ValueError("unsupported Task 349 source inventory")
    unsigned = dict(value)
    observed_digest = unsigned.pop("inventory_digest", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("Task 349 source inventory digest mismatch")
    if (
        value.get("source_revision") != SOURCE_REVISION
        or value.get("bucket") != BUCKET
        or value.get("raw_prefix") != RAW_PREFIX
    ):
        raise ValueError("Task 349 source identity differs")
    summary = value.get("summary", {})
    if (
        summary.get("raw_object_count") != EXPECTED_RAW_OBJECTS
        or summary.get("raw_bytes") != EXPECTED_RAW_BYTES
    ):
        raise ValueError("Task 349 complete Raw identity differs")

    configs = value.get("configs", {})
    if set(configs) != set(FAMILY_BY_NAME):
        raise ValueError("Task 349 inventory config families differ")
    for family in FAMILIES:
        config = configs[family.name]
        if (
            config.get("key") != family.config_key
            or config.get("row_count") != family.config_rows
            or not config.get("version_id")
            or len(str(config.get("sha256", ""))) != 64
        ):
            raise ValueError(f"Task 349 {family.name} config identity differs")

    archives = tuple(
        Archive(key=item[0], version_id=item[1], etag=item[2], size=int(item[3]))
        for item in value["archives"]
    )
    expected_archive_count = sum(
        family.source_archives + family.target_archives for family in FAMILIES
    )
    if len(archives) != expected_archive_count:
        raise ValueError("Task 349 complete archive count differs")
    if any(
        not item.key or not item.version_id or not item.etag or item.size <= 0
        for item in archives
    ):
        raise ValueError("Task 349 archive identity is incomplete")
    if len({item.key for item in archives}) != len(archives):
        raise ValueError("Task 349 archive keys are not unique")
    source_members = _member_map(value["source_members"], archives)
    target_members = _member_map(value["target_members"], archives)
    for family in FAMILIES:
        src_keys = {
            archive.key
            for archive in archives
            if archive.key.startswith(family.source_archive_prefix)
        }
        target_keys = {
            archive.key
            for archive in archives
            if archive.key.startswith(family.target_archive_prefix)
        }
        if len(src_keys) != family.source_archives:
            raise ValueError(f"Task 349 {family.name} source archive count differs")
        if len(target_keys) != family.target_archives:
            raise ValueError(f"Task 349 {family.name} target archive count differs")
    known_archive_keys = {
        archive.key
        for archive in archives
        if any(
            archive.key.startswith(family.source_archive_prefix)
            or archive.key.startswith(family.target_archive_prefix)
            for family in FAMILIES
        )
    }
    if len(known_archive_keys) != len(archives):
        raise ValueError("Task 349 inventory contains an unknown archive prefix")
    return SourceInventory(
        raw=value,
        archives=archives,
        configs=configs,
        source_members=source_members,
        target_members=target_members,
    )
