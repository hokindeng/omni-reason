"""Exact-VersionId access to Task 311's Task 309 + supplement composite Raw."""

from __future__ import annotations

import hashlib
import io
import json
import os
import tempfile
import urllib.parse
import zipfile
from contextlib import ExitStack
from pathlib import Path
from typing import Any, BinaryIO


EXPECTED_VIDEO_COUNT = 5_440
EXPECTED_SHARED_VIDEO_COUNT = 3_821
EXPECTED_SUPPLEMENT_VIDEO_COUNT = 1_619
EXPECTED_SHARED_ARCHIVE_COUNT = 9


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urllib.parse.urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Malformed s3:// URI: {uri}")
    if parsed.query or parsed.fragment or parsed.username or parsed.password:
        raise ValueError("S3 URI must not contain credentials, query, or fragment")
    return parsed.netloc, parsed.path.strip("/")


class S3RangeReader(io.RawIOBase):
    """Seekable exact-version S3 reader without a credential-bearing URL."""

    def __init__(
        self,
        s3: Any,
        *,
        bucket: str,
        key: str,
        version_id: str,
        size: int,
    ) -> None:
        super().__init__()
        self.s3 = s3
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.size = size
        self.position = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            position = offset
        elif whence == os.SEEK_CUR:
            position = self.position + offset
        elif whence == os.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Unsupported seek mode: {whence}")
        if position < 0:
            raise ValueError("Negative S3 seek")
        self.position = min(position, self.size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size or size == 0:
            return b""
        end = (
            self.size - 1
            if size is None or size < 0
            else min(self.size - 1, self.position + size - 1)
        )
        response = self.s3.get_object(
            Bucket=self.bucket,
            Key=self.key,
            VersionId=self.version_id,
            Range=f"bytes={self.position}-{end}",
        )
        try:
            payload = response["Body"].read()
        finally:
            response["Body"].close()
        expected = end - self.position + 1
        if len(payload) != expected:
            raise OSError(f"Short exact-version S3 read: s3://{self.bucket}/{self.key}")
        self.position = end + 1
        return payload


def load_inventory(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        not isinstance(value, dict)
        or value.get("schema") != "task311-composite-raw-inventory/1"
        or value.get("status") != "PASS"
    ):
        raise ValueError("Task 311 composite Raw inventory is not complete PASS")
    manifest_sha256 = value.get("manifest_sha256")
    unsigned = {key: item for key, item in value.items() if key != "manifest_sha256"}
    if (
        not isinstance(manifest_sha256, str)
        or hashlib.sha256(canonical_bytes(unsigned)).hexdigest() != manifest_sha256
    ):
        raise ValueError("Task 311 Raw manifest digest differs")
    videos = value.get("videos")
    if (
        not isinstance(videos, list)
        or value.get("video_count") != EXPECTED_VIDEO_COUNT
        or len(videos) != EXPECTED_VIDEO_COUNT
        or value.get("shared_video_count") != EXPECTED_SHARED_VIDEO_COUNT
        or value.get("supplement_video_count") != EXPECTED_SUPPLEMENT_VIDEO_COUNT
    ):
        raise ValueError("Task 311 composite Raw video census differs")
    logical_members = [item.get("logical_member") for item in videos]
    if any(not isinstance(item, str) or not item for item in logical_members):
        raise ValueError("Task 311 Raw video has malformed logical identity")
    if len(set(logical_members)) != len(logical_members):
        raise ValueError("Task 311 Raw logical video identity is duplicated")
    backend_counts = {
        name: sum(item.get("backend") == name for item in videos)
        for name in (
            "task309_shared_zip_member",
            "task311_supplement_object",
        )
    }
    if backend_counts != {
        "task309_shared_zip_member": EXPECTED_SHARED_VIDEO_COUNT,
        "task311_supplement_object": EXPECTED_SUPPLEMENT_VIDEO_COUNT,
    }:
        raise ValueError(f"Task 311 Raw backend census differs: {backend_counts}")
    shared_archives = value.get("shared_archives")
    objects = value.get("objects")
    if (
        not isinstance(shared_archives, list)
        or len(shared_archives) != EXPECTED_SHARED_ARCHIVE_COUNT
        or not isinstance(objects, list)
        or value.get("object_count") != len(objects)
    ):
        raise ValueError("Task 311 Raw object/archive census differs")
    inventory_sha256 = value.get("inventory_sha256")
    inventory_payload = {
        "shared_archives": shared_archives,
        "objects": objects,
        "videos": videos,
    }
    if (
        not isinstance(inventory_sha256, str)
        or hashlib.sha256(canonical_bytes(inventory_payload)).hexdigest()
        != inventory_sha256
    ):
        raise ValueError("Task 311 Raw inventory digest differs")
    return value


def write_stream_create_only(
    destination: Path,
    source: BinaryIO,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> str:
    if destination.exists():
        if (
            not destination.is_file()
            or destination.stat().st_size != expected_bytes
            or sha256_file(destination) != expected_sha256
        ):
            raise FileExistsError(f"Existing materialized file differs: {destination}")
        return "SKIPPED_EXACT"
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as target:
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                target.write(block)
                digest.update(block)
                size += len(block)
            target.flush()
            os.fsync(target.fileno())
        if size != expected_bytes or digest.hexdigest() != expected_sha256:
            raise ValueError(f"Materialized bytes differ: {destination}")
        try:
            os.link(temporary, destination)
        except FileExistsError as error:
            raise FileExistsError(
                f"Materialized destination appeared concurrently: {destination}"
            ) from error
    finally:
        temporary.unlink(missing_ok=True)
    return "CREATED"


def materialize_object(s3: Any, record: dict[str, Any], destination: Path) -> str:
    bucket, key = parse_s3_uri(record["s3_uri"])
    response = s3.get_object(
        Bucket=bucket,
        Key=key,
        VersionId=record["version_id"],
    )
    try:
        return write_stream_create_only(
            destination,
            response["Body"],
            expected_bytes=int(record["bytes"]),
            expected_sha256=record["sha256"],
        )
    finally:
        response["Body"].close()


class CompositeRawReader:
    """Reuse exact shared ZIP sessions and materialize one verified video at a time."""

    def __init__(self, s3: Any, inventory: dict[str, Any]) -> None:
        self.s3 = s3
        self.inventory = inventory
        self._stack = ExitStack()
        self._archives: dict[tuple[str, str], zipfile.ZipFile] = {}
        self._archive_records = {
            (item["s3_uri"], item["version_id"]): item
            for item in inventory["shared_archives"]
        }

    def __enter__(self) -> CompositeRawReader:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    def close(self) -> None:
        self._stack.close()

    def _archive(self, record: dict[str, Any]) -> zipfile.ZipFile:
        identity = (record["uri"], record["version_id"])
        cached = self._archives.get(identity)
        if cached is not None:
            return cached
        archive_record = self._archive_records.get(identity)
        if archive_record is None:
            raise ValueError(f"Missing shared archive identity: {record['uri']}")
        bucket, key = parse_s3_uri(archive_record["s3_uri"])
        archive = self._stack.enter_context(
            zipfile.ZipFile(
                S3RangeReader(
                    self.s3,
                    bucket=bucket,
                    key=key,
                    version_id=archive_record["version_id"],
                    size=int(archive_record["bytes"]),
                )
            )
        )
        self._archives[identity] = archive
        return archive

    def materialize_video(self, record: dict[str, Any], destination: Path) -> str:
        backend = record.get("backend")
        if backend == "task311_supplement_object":
            return materialize_object(
                self.s3,
                {**record, "s3_uri": record["uri"]},
                destination,
            )
        if backend != "task309_shared_zip_member":
            raise ValueError(f"Unknown Task 311 Raw backend: {backend}")
        archive = self._archive(record)
        try:
            info = archive.getinfo(record["archive_member"])
        except KeyError as error:
            raise ValueError(
                f"Shared ZIP member is missing: {record['archive_member']}"
            ) from error
        with archive.open(info, "r") as source:
            return write_stream_create_only(
                destination,
                source,
                expected_bytes=int(record["bytes"]),
                expected_sha256=record["sha256"],
            )
