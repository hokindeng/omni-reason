"""Strict publisher and staged-Raw inventories for Task 403."""

from __future__ import annotations

import gzip
import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import (
    DATASET,
    EXPECTED_ARCHIVES,
    EXPECTED_PUBLISHER_ARCHIVE_BYTES,
    EXPECTED_SCENES,
    PARTITION_RANGES,
    RAW_S3_URI,
    REQUIRED_ARCHIVES,
    SOURCE_DATASET_REVISION,
)


SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def canonical_digest(value: dict[str, Any], digest_field: str) -> str:
    payload = dict(value)
    payload.pop(digest_field, None)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"inventory root must be an object: {path}")
    return value


@dataclass(frozen=True)
class PublisherArchive:
    name: str
    bytes: int
    sha256: str
    url: str


@dataclass(frozen=True)
class PublisherScene:
    partition: str
    scene_id: str
    archives: tuple[PublisherArchive, ...]

    def archive(self, name: str) -> PublisherArchive:
        for record in self.archives:
            if record.name == name:
                return record
        raise KeyError(name)


@dataclass(frozen=True)
class PublisherInventory:
    path: Path
    digest: str
    scenes: tuple[PublisherScene, ...]

    def scene(self, partition: str, scene_id: str) -> PublisherScene:
        key = (partition, scene_id)
        for record in self.scenes:
            if (record.partition, record.scene_id) == key:
                return record
        raise KeyError(f"publisher scene absent: {partition}/{scene_id}")


@dataclass(frozen=True)
class StagedArchive:
    publisher: PublisherArchive
    s3_uri: str
    version_id: str
    etag: str


@dataclass(frozen=True)
class StagedScene:
    partition: str
    scene_id: str
    archives: tuple[StagedArchive, ...]

    def archive(self, name: str) -> StagedArchive:
        for record in self.archives:
            if record.publisher.name == name:
                return record
        raise KeyError(name)


@dataclass(frozen=True)
class StagedInventory:
    path: Path
    digest: str
    publisher_inventory_sha256: str
    scenes: tuple[StagedScene, ...]

    def scene(self, partition: str, scene_id: str) -> StagedScene:
        key = (partition, scene_id)
        for record in self.scenes:
            if (record.partition, record.scene_id) == key:
                return record
        raise KeyError(f"staged scene absent: {partition}/{scene_id}")


def expected_scene_keys() -> tuple[tuple[str, str], ...]:
    result: list[tuple[str, str]] = []
    for partition, prefix, first, last in PARTITION_RANGES:
        result.extend(
            (partition, f"{prefix}_{index:06d}")
            for index in range(first, last + 1)
        )
    if len(result) != EXPECTED_SCENES or len(set(result)) != EXPECTED_SCENES:
        raise ValueError("Task 403 scene roster differs")
    return tuple(result)


def _publisher_archive(value: dict[str, Any], partition: str, scene_id: str) -> PublisherArchive:
    required = {"name", "bytes", "sha256", "url"}
    if not isinstance(value, dict) or set(value) != required:
        raise ValueError(f"publisher archive fields differ for {partition}/{scene_id}")
    name = value["name"]
    size = value["bytes"]
    digest = value["sha256"]
    url = value["url"]
    expected_url = (
        f"https://huggingface.co/datasets/{DATASET}/resolve/"
        f"{SOURCE_DATASET_REVISION}/{partition}/{scene_id}/{name}"
    )
    if (
        name not in REQUIRED_ARCHIVES
        or not isinstance(size, int)
        or size <= 0
        or not isinstance(digest, str)
        or not SHA256_RE.fullmatch(digest)
        or url != expected_url
    ):
        raise ValueError(f"invalid publisher archive for {partition}/{scene_id}/{name}")
    return PublisherArchive(name=name, bytes=size, sha256=digest, url=url)


def load_publisher_inventory(path: str | Path) -> PublisherInventory:
    source = Path(path)
    value = read_json(source)
    if set(value) != {
        "schema_version",
        "dataset",
        "revision",
        "scene_count",
        "archive_count",
        "archive_bytes",
        "scenes",
        "inventory_sha256",
    }:
        raise ValueError("publisher inventory fields differ")
    if value.get("schema_version") != "task403-publisher-inventory/1":
        raise ValueError("publisher inventory schema differs")
    if value.get("dataset") != DATASET or value.get("revision") != SOURCE_DATASET_REVISION:
        raise ValueError("publisher inventory source identity differs")
    digest = value.get("inventory_sha256")
    if not isinstance(digest, str) or digest != canonical_digest(value, "inventory_sha256"):
        raise ValueError("publisher inventory digest differs")
    raw_scenes = value.get("scenes")
    if not isinstance(raw_scenes, list):
        raise ValueError("publisher inventory scenes must be a list")
    scenes: list[PublisherScene] = []
    for item in raw_scenes:
        if not isinstance(item, dict) or set(item) != {"partition", "scene_id", "archives"}:
            raise ValueError("publisher scene fields differ")
        partition = item["partition"]
        scene_id = item["scene_id"]
        archives = tuple(
            _publisher_archive(record, partition, scene_id)
            for record in item["archives"]
        )
        if tuple(record.name for record in archives) != REQUIRED_ARCHIVES:
            raise ValueError(f"archive order/set differs for {partition}/{scene_id}")
        scenes.append(PublisherScene(partition, scene_id, archives))
    if tuple((scene.partition, scene.scene_id) for scene in scenes) != expected_scene_keys():
        raise ValueError("publisher inventory scene order/range differs")
    archive_count = sum(len(scene.archives) for scene in scenes)
    byte_count = sum(item.bytes for scene in scenes for item in scene.archives)
    if archive_count != EXPECTED_ARCHIVES or byte_count != EXPECTED_PUBLISHER_ARCHIVE_BYTES:
        raise ValueError("publisher inventory counts/bytes differ")
    if (
        value["scene_count"] != EXPECTED_SCENES
        or value["archive_count"] != archive_count
        or value["archive_bytes"] != byte_count
    ):
        raise ValueError("publisher inventory declared totals differ")
    return PublisherInventory(source, digest, tuple(scenes))


def load_staged_inventory(
    path: str | Path,
    *,
    publisher: PublisherInventory,
) -> StagedInventory:
    source = Path(path)
    value = read_json(source)
    if set(value) != {
        "schema_version",
        "dataset",
        "revision",
        "publisher_inventory_sha256",
        "raw_s3_prefix",
        "scene_count",
        "archive_count",
        "archive_bytes",
        "scenes",
        "inventory_sha256",
    }:
        raise ValueError("staged source inventory fields differ")
    if value.get("schema_version") != "task403-staged-source-inventory/1":
        raise ValueError("staged source inventory schema differs")
    if (
        value.get("dataset") != DATASET
        or value.get("revision") != SOURCE_DATASET_REVISION
        or value.get("publisher_inventory_sha256") != publisher.digest
        or value.get("raw_s3_prefix") != RAW_S3_URI
    ):
        raise ValueError("staged source inventory identity differs")
    digest = value.get("inventory_sha256")
    if not isinstance(digest, str) or digest != canonical_digest(value, "inventory_sha256"):
        raise ValueError("staged source inventory digest differs")
    raw_scenes = value.get("scenes")
    if not isinstance(raw_scenes, list) or not raw_scenes:
        raise ValueError("staged source inventory must contain scenes")
    scenes: list[StagedScene] = []
    observed_keys: list[tuple[str, str]] = []
    for item in raw_scenes:
        if not isinstance(item, dict) or set(item) != {"partition", "scene_id", "archives"}:
            raise ValueError("staged scene fields differ")
        partition = item["partition"]
        scene_id = item["scene_id"]
        canonical = publisher.scene(partition, scene_id)
        archives: list[StagedArchive] = []
        if (
            not isinstance(item["archives"], list)
            or len(item["archives"]) != len(REQUIRED_ARCHIVES)
        ):
            raise ValueError("staged scene archives must be a list")
        for record, expected in zip(item["archives"], canonical.archives):
            fields = {"name", "bytes", "sha256", "publisher_url", "s3_uri", "version_id", "etag"}
            if not isinstance(record, dict) or set(record) != fields:
                raise ValueError("staged archive fields differ")
            if (
                record["name"] != expected.name
                or record["bytes"] != expected.bytes
                or record["sha256"] != expected.sha256
                or record["publisher_url"] != expected.url
            ):
                raise ValueError("staged archive publisher identity differs")
            expected_uri = f"{RAW_S3_URI}{partition}/{scene_id}/{expected.name}"
            if (
                record["s3_uri"] != expected_uri
                or not isinstance(record["version_id"], str)
                or not record["version_id"]
                or not isinstance(record["etag"], str)
                or not record["etag"]
            ):
                raise ValueError("staged archive S3 identity differs")
            archives.append(
                StagedArchive(expected, record["s3_uri"], record["version_id"], record["etag"])
            )
        if len(archives) != len(REQUIRED_ARCHIVES):
            raise ValueError("staged archive count differs")
        observed_keys.append((partition, scene_id))
        scenes.append(StagedScene(partition, scene_id, tuple(archives)))
    order = {key: index for index, key in enumerate(expected_scene_keys())}
    if len(observed_keys) != len(set(observed_keys)) or observed_keys != sorted(observed_keys, key=order.__getitem__):
        raise ValueError("staged scenes must be unique canonical-order subset")
    archive_count = sum(len(scene.archives) for scene in scenes)
    byte_count = sum(
        archive.publisher.bytes for scene in scenes for archive in scene.archives
    )
    if (
        value["scene_count"] != len(scenes)
        or value["archive_count"] != archive_count
        or value["archive_bytes"] != byte_count
    ):
        raise ValueError("staged source inventory declared totals differ")
    return StagedInventory(source, digest, publisher.digest, tuple(scenes))
