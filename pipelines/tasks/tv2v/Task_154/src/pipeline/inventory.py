"""Load and validate the immutable ReCo style-subset tar-member inventory."""

from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .config import (
    CONFIG_KEY,
    EXPECTED_CONFIG_ROWS,
    EXPECTED_SRC_ARCHIVES,
    EXPECTED_TARGET_ARCHIVES,
    EXPECTED_UNIQUE_SOURCE_MEMBERS,
    EXPECTED_UNIQUE_TARGET_MEMBERS,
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
    archive: Archive
    name: str
    offset_data: int
    size: int
    duplicate_sha256: str | None


@dataclass(frozen=True)
class SourceInventory:
    raw: dict[str, Any]
    archives: tuple[Archive, ...]
    source_members: dict[str, tuple[Member, ...]]
    target_members: dict[str, tuple[Member, ...]]

    @property
    def digest(self) -> str:
        return str(self.raw["inventory_digest"])

    @property
    def config(self) -> dict[str, Any]:
        return self.raw["config"]

    def resolve(self, logical_path: str, *, role: str) -> Member:
        basename = PurePosixPath(logical_path).name
        pool = self.source_members if role == "input" else self.target_members
        locations = pool.get(basename)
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
) -> dict[str, tuple[Member, ...]]:
    grouped: dict[str, list[Member]] = {}
    for row in rows:
        if len(row) != 5:
            raise ValueError("inventory member rows must have five fields")
        name, archive_index, offset_data, size, duplicate_sha256 = row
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
            not isinstance(duplicate_sha256, str)
            or len(duplicate_sha256) != 64
        ):
            raise ValueError("invalid duplicate-member SHA-256")
        grouped.setdefault(name, []).append(
            Member(
                archive=archive,
                name=name,
                offset_data=int(offset_data),
                size=int(size),
                duplicate_sha256=duplicate_sha256,
            )
        )
    return {
        name: tuple(
            sorted(items, key=lambda item: (item.archive.key, item.offset_data))
        )
        for name, items in grouped.items()
    }


def load_inventory(path: Path) -> SourceInventory:
    body = gzip.decompress(path.read_bytes())
    value = json.loads(body)
    if value.get("schema_version") != "task154-reco-style-source-inventory/1":
        raise ValueError("unsupported Task 154 style source inventory")
    unsigned = dict(value)
    observed_digest = unsigned.pop("inventory_digest", None)
    if observed_digest != canonical_digest(unsigned):
        raise ValueError("Task 154 source inventory digest mismatch")
    if value.get("source_revision") != SOURCE_REVISION:
        raise ValueError("Task 154 source revision differs")
    config = value.get("config", {})
    if config.get("key") != CONFIG_KEY or config.get("row_count") != EXPECTED_CONFIG_ROWS:
        raise ValueError("Task 154 config identity/count differs")
    archives = tuple(
        Archive(
            key=item[0], version_id=item[1], etag=item[2], size=int(item[3])
        )
        for item in value["archives"]
    )
    if any(
        not archive.key
        or not archive.version_id
        or not archive.etag
        or archive.size <= 0
        for archive in archives
    ):
        raise ValueError("Task 154 archive identity is incomplete")
    source_members = _member_map(value["source_members"], archives)
    target_members = _member_map(value["target_members"], archives)
    if len(source_members) != EXPECTED_UNIQUE_SOURCE_MEMBERS:
        raise ValueError("Task 154 unique source-member count differs")
    if len(target_members) != EXPECTED_UNIQUE_TARGET_MEMBERS:
        raise ValueError("Task 154 unique target-member count differs")
    src_archives = {item.archive.key for items in source_members.values() for item in items}
    target_archives = {
        item.archive.key for items in target_members.values() for item in items
    }
    if len(src_archives) != EXPECTED_SRC_ARCHIVES:
        raise ValueError("Task 154 source archive count differs")
    if len(target_archives) != EXPECTED_TARGET_ARCHIVES:
        raise ValueError("Task 154 target archive count differs")
    return SourceInventory(
        raw=value,
        archives=archives,
        source_members=source_members,
        target_members=target_members,
    )
