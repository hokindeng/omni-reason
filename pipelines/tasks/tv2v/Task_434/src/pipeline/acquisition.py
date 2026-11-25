"""Seal Task 434's exact-version canonical Raw acquisition receipt.

The receipt builder is deliberately a read-only S3 verifier.  It discovers the
current canonical Raw VersionId for every object named by the frozen source
manifest, performs a complete GET of that exact version, hashes every returned
byte, and requires the local worker copy to have the same size and SHA-256.
The canonical receipt and its sibling marker are then published create-only.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
from base64 import b64decode, b64encode
from binascii import Error as Base64Error
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .config import CATALOG_BYTES, CATALOG_SHA256, RAW_PREFIX, TASK_ID
from .source import verify_manifest_publication


ACQUISITION_SCHEMA = "task434-sevir-acquisition-receipt/2"
ACQUISITION_MARKER_SCHEMA = "1.0"
ACQUISITION_PROTOCOL = "task434-acquisition-create-only-commit-marker-v1"
SOURCE_BUCKET = "sevir"
SOURCE_REGION = "us-west-2"
RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_REGION = "us-east-2"
RAW_KEY_PREFIX = RAW_PREFIX.removeprefix(f"s3://{RAW_BUCKET}/")
EXPECTED_BUCKET_OWNER = "__OMNI_AWS_ACCOUNT__"
EXPECTED_TAGS = MappingProxyType(
    {"Owner": "task-owner", "Stage": "Raw", "Task": TASK_ID}
)
EXPECTED_OBJECT_COUNT = 31
EXPECTED_TOTAL_BYTES = 214_782_726_687
READ_CHUNK_BYTES = 8 * 1024 * 1024

_ETAG = re.compile(r"^[0-9a-f]{32}(?:-[1-9][0-9]*)?$")
_CHECKSUM = re.compile(r"^[A-Za-z0-9+/]+={0,2}(?:-[1-9][0-9]*)?$")


class AcquisitionError(RuntimeError):
    """Canonical Raw or its receipt violates the Task 434 contract."""


@dataclass(frozen=True)
class AcquisitionObject:
    relative_key: str
    bytes: int
    sha256: str
    source_bucket: str
    source_key: str
    source_etag: str
    source_last_modified: str
    raw_bucket: str
    raw_key: str
    raw_version_id: str
    raw_etag: str
    raw_checksum_sha256: str
    raw_checksum_type: str
    raw_server_side_encryption: str
    raw_tags: Mapping[str, str]

    @property
    def versioned_raw_uri(self) -> str:
        from urllib.parse import quote

        return (
            f"s3://{self.raw_bucket}/{self.raw_key}?versionId="
            f"{quote(self.raw_version_id, safe='')}"
        )


@dataclass(frozen=True)
class VerifiedAcquisitionReceipt:
    receipt_path: Path
    marker_path: Path
    receipt_bytes: bytes
    marker_bytes: bytes
    receipt_sha256: str
    source_manifest_sha256: str
    objects: Mapping[str, AcquisitionObject]


@dataclass(frozen=True)
class _Paths:
    directory: Path
    receipt: Path
    marker: Path


@dataclass(frozen=True)
class _OpenDirectory:
    paths: _Paths
    descriptor: int
    device: int
    inode: int


@dataclass(frozen=True)
class _OpenRoot:
    path: Path
    descriptor: int
    device: int
    inode: int


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _sha256(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise AcquisitionError(f"{label} must be a lowercase SHA-256")
    return value


def _paths(path: Path) -> _Paths:
    destination = Path(path)
    if ".." in destination.parts or destination.name in {"", ".", ".."}:
        raise AcquisitionError("unsafe Task 434 acquisition receipt destination")
    try:
        parent = destination.parent.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
        raise AcquisitionError("acquisition receipt parent is not traversable") from error
    try:
        metadata = os.stat(parent, follow_symlinks=False)
    except OSError as error:
        raise AcquisitionError("acquisition receipt parent vanished") from error
    if not stat.S_ISDIR(metadata.st_mode):
        raise AcquisitionError("acquisition receipt parent is not a directory")
    receipt = parent / destination.name
    return _Paths(parent, receipt, parent / f"{receipt.name}.commit.json")


def _stable(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _assert_directory(directory: _OpenDirectory) -> None:
    try:
        path_stat = os.stat(directory.paths.directory, follow_symlinks=False)
        descriptor_stat = os.fstat(directory.descriptor)
    except OSError as error:
        raise AcquisitionError("acquisition receipt directory binding changed") from error
    expected = (directory.device, directory.inode)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or not stat.S_ISDIR(descriptor_stat.st_mode)
        or (path_stat.st_dev, path_stat.st_ino) != expected
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected
    ):
        raise AcquisitionError("acquisition receipt directory binding changed")


@contextmanager
def _open_directory(paths: _Paths) -> Iterable[_OpenDirectory]:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise AcquisitionError("acquisition receipt publication requires no-follow I/O")
    try:
        descriptor = os.open(
            paths.directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except OSError as error:
        raise AcquisitionError("cannot safely open acquisition receipt parent") from error
    try:
        metadata = os.fstat(descriptor)
        opened = _OpenDirectory(paths, descriptor, metadata.st_dev, metadata.st_ino)
        _assert_directory(opened)
        yield opened
        _assert_directory(opened)
    finally:
        os.close(descriptor)


def _entry_name(directory: _OpenDirectory, path: Path) -> str:
    if path.parent != directory.paths.directory or path.name in {"", ".", ".."}:
        raise AcquisitionError("acquisition publication escaped its directory")
    return path.name


def _read_entry(directory: _OpenDirectory, path: Path) -> bytes:
    name = _entry_name(directory, path)
    try:
        descriptor = os.open(
            name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=directory.descriptor
        )
    except OSError as error:
        raise AcquisitionError(f"cannot safely read acquisition file: {name}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise AcquisitionError(f"acquisition file is not regular: {name}")
        chunks: list[bytes] = []
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            chunks.append(block)
        after = os.fstat(descriptor)
        path_stat = os.stat(name, dir_fd=directory.descriptor, follow_symlinks=False)
        payload = b"".join(chunks)
        if (
            len(payload) != before.st_size
            or _stable(before) != _stable(after)
            or _stable(after) != _stable(path_stat)
        ):
            raise AcquisitionError(f"acquisition file changed while read: {name}")
        return payload
    finally:
        os.close(descriptor)


def _exists(directory: _OpenDirectory, path: Path) -> bool:
    try:
        os.stat(
            _entry_name(directory, path),
            dir_fd=directory.descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return False
    except OSError as error:
        raise AcquisitionError("cannot inspect acquisition publication") from error
    return True


def _create_or_verify(directory: _OpenDirectory, path: Path, payload: bytes) -> None:
    if _exists(directory, path):
        if _read_entry(directory, path) != payload:
            raise AcquisitionError(f"refusing conflicting receipt file: {path.name}")
        return
    descriptor = -1
    temporary = ""
    for _ in range(128):
        candidate = f".{path.name}.{secrets.token_hex(16)}.tmp"
        try:
            descriptor = os.open(
                candidate,
                os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                0o600,
                dir_fd=directory.descriptor,
            )
        except FileExistsError:
            continue
        temporary = candidate
        break
    if descriptor < 0:
        raise AcquisitionError("cannot allocate private acquisition receipt file")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _assert_directory(directory)
        try:
            os.link(
                temporary,
                _entry_name(directory, path),
                src_dir_fd=directory.descriptor,
                dst_dir_fd=directory.descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            if _read_entry(directory, path) != payload:
                raise AcquisitionError(f"refusing conflicting receipt file: {path.name}")
        os.fsync(directory.descriptor)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary:
            try:
                os.unlink(temporary, dir_fd=directory.descriptor)
            except FileNotFoundError:
                pass
    _assert_directory(directory)


def _marker(receipt_path: Path, receipt_bytes: bytes) -> dict[str, Any]:
    return {
        "schema_version": ACQUISITION_MARKER_SCHEMA,
        "protocol": ACQUISITION_PROTOCOL,
        "state": "COMMITTED",
        "receipt": {
            "file": receipt_path.name,
            "bytes": len(receipt_bytes),
            "sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        },
    }


def _commit(directory: _OpenDirectory, receipt_bytes: bytes) -> None:
    paths = directory.paths
    marker_bytes = _canonical_json_bytes(_marker(paths.receipt, receipt_bytes))
    if _exists(directory, paths.marker):
        if _read_entry(directory, paths.marker) != marker_bytes:
            raise AcquisitionError("conflicting acquisition commit marker")
        if not _exists(directory, paths.receipt):
            raise AcquisitionError("committed acquisition receipt payload is missing")
        if _read_entry(directory, paths.receipt) != receipt_bytes:
            raise AcquisitionError("conflicting committed acquisition receipt")
        return
    _create_or_verify(directory, paths.receipt, receipt_bytes)
    _create_or_verify(directory, paths.marker, marker_bytes)
    if _read_entry(directory, paths.receipt) != receipt_bytes:
        raise AcquisitionError("acquisition receipt changed after commit")
    os.fsync(directory.descriptor)


def _canonical_relative_key(value: Any) -> str:
    if not isinstance(value, str) or not value or "\\" in value:
        raise AcquisitionError("acquisition relative key is invalid")
    path = PurePosixPath(value)
    if (
        path.is_absolute()
        or path.as_posix() != value
        or any(part in {"", ".", ".."} for part in path.parts)
    ):
        raise AcquisitionError("acquisition relative key is not canonical")
    return value


def _etag(value: Any, *, label: str, stored: bool = False) -> str:
    if not isinstance(value, str):
        raise AcquisitionError(f"{label} ETag is missing")
    if value.startswith('"') != value.endswith('"'):
        raise AcquisitionError(f"{label} ETag quoting is invalid")
    normalized = value.strip('"')
    if _ETAG.fullmatch(normalized) is None or (stored and value != normalized):
        raise AcquisitionError(f"{label} ETag is invalid")
    return normalized


def _checksum(value: Any) -> str:
    if not isinstance(value, str) or _CHECKSUM.fullmatch(value) is None:
        raise AcquisitionError("Raw SHA-256 checksum is missing or invalid")
    encoded = value.rsplit("-", 1)[0] if re.search(r"-[1-9][0-9]*$", value) else value
    try:
        decoded = b64decode(encoded, validate=True)
    except (Base64Error, ValueError) as error:
        raise AcquisitionError("Raw SHA-256 checksum is not canonical base64") from error
    if len(decoded) != hashlib.sha256().digest_size:
        raise AcquisitionError("Raw SHA-256 checksum has the wrong digest length")
    if b64encode(decoded).decode("ascii") != encoded:
        raise AcquisitionError("Raw SHA-256 checksum base64 is not canonical")
    return value


def _nonempty(value: Any, *, label: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(character) < 0x20 or ord(character) == 0x7F for character in value)
    ):
        raise AcquisitionError(f"{label} must be non-empty canonical text")
    return value


def _version_id(value: Any) -> str:
    version_id = _nonempty(value, label="Raw VersionId")
    if version_id == "null":
        raise AcquisitionError("Raw VersionId must identify an immutable version")
    return version_id


def _timestamp(value: Any) -> str:
    if not isinstance(value, str):
        raise AcquisitionError("source LastModified must be text")
    try:
        parsed = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(
            tzinfo=timezone.utc
        )
    except ValueError as error:
        raise AcquisitionError("source LastModified is not canonical UTC") from error
    if parsed.strftime("%Y-%m-%dT%H:%M:%SZ") != value:
        raise AcquisitionError("source LastModified is not canonical UTC")
    return value


def parse_acquisition_object(item: Any) -> AcquisitionObject:
    if not isinstance(item, dict) or set(item) != {
        "relative_key",
        "bytes",
        "sha256",
        "source",
        "raw",
    }:
        raise AcquisitionError("acquisition object has the wrong exact schema")
    source = item["source"]
    raw = item["raw"]
    if not isinstance(source, dict) or set(source) != {
        "bucket",
        "key",
        "etag",
        "last_modified",
    }:
        raise AcquisitionError("acquisition source provenance has the wrong schema")
    if not isinstance(raw, dict) or set(raw) != {
        "bucket",
        "key",
        "version_id",
        "etag",
        "checksum_sha256",
        "checksum_type",
        "server_side_encryption",
        "tags",
    }:
        raise AcquisitionError("acquisition Raw identity has the wrong schema")
    relative_key = _canonical_relative_key(item["relative_key"])
    byte_count = item["bytes"]
    if not isinstance(byte_count, int) or isinstance(byte_count, bool) or byte_count <= 0:
        raise AcquisitionError("acquisition object bytes must be a positive integer")
    tags = raw["tags"]
    if not isinstance(tags, dict) or tags != dict(EXPECTED_TAGS):
        raise AcquisitionError("canonical Raw tags do not match Task 434")
    source_key = _canonical_relative_key(source["key"])
    raw_key = _canonical_relative_key(raw["key"])
    if source["bucket"] != SOURCE_BUCKET or source_key != relative_key:
        raise AcquisitionError("upstream SEVIR provenance is not exact")
    if raw["bucket"] != RAW_BUCKET or raw_key != RAW_KEY_PREFIX + relative_key:
        raise AcquisitionError("canonical Raw bucket/key binding is not exact")
    checksum_type = raw["checksum_type"]
    if checksum_type not in {"FULL_OBJECT", "COMPOSITE"}:
        raise AcquisitionError("canonical Raw checksum type is invalid")
    encryption = raw["server_side_encryption"]
    if encryption != "AES256":
        raise AcquisitionError("canonical Raw object is not AES256 encrypted")
    return AcquisitionObject(
        relative_key=relative_key,
        bytes=byte_count,
        sha256=_sha256(item["sha256"], label="acquisition object digest"),
        source_bucket=SOURCE_BUCKET,
        source_key=source_key,
        source_etag=_etag(source["etag"], label="source", stored=True),
        source_last_modified=_timestamp(source["last_modified"]),
        raw_bucket=RAW_BUCKET,
        raw_key=raw_key,
        raw_version_id=_version_id(raw["version_id"]),
        raw_etag=_etag(raw["etag"], label="Raw", stored=True),
        raw_checksum_sha256=_checksum(raw["checksum_sha256"]),
        raw_checksum_type=checksum_type,
        raw_server_side_encryption=encryption,
        raw_tags=MappingProxyType(dict(tags)),
    )


def _parse_receipt(
    receipt_bytes: bytes,
    *,
    expected_source_manifest_sha256: str,
    expected_relative_keys: set[str],
    expected_total_bytes: int | None,
) -> tuple[str, dict[str, AcquisitionObject]]:
    try:
        value = json.loads(receipt_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise AcquisitionError("acquisition receipt is not UTF-8 JSON") from error
    if _canonical_json_bytes(value) != receipt_bytes:
        raise AcquisitionError("acquisition receipt is not canonical JSON")
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "task",
        "owner",
        "source_manifest_sha256",
        "source",
        "raw",
        "objects",
        "summary",
    }:
        raise AcquisitionError("acquisition receipt has the wrong exact schema")
    if value["schema_version"] != ACQUISITION_SCHEMA:
        raise AcquisitionError("acquisition receipt schema version is wrong")
    if value["task"] != TASK_ID or value["owner"] != "task-owner":
        raise AcquisitionError("acquisition receipt Task/Owner identity is wrong")
    if value["source_manifest_sha256"] != expected_source_manifest_sha256:
        raise AcquisitionError("acquisition receipt source manifest identity is wrong")
    if value["source"] != {"bucket": SOURCE_BUCKET, "region": SOURCE_REGION}:
        raise AcquisitionError("acquisition receipt source location is wrong")
    if value["raw"] != {
        "bucket": RAW_BUCKET,
        "expected_bucket_owner": EXPECTED_BUCKET_OWNER,
        "prefix": RAW_KEY_PREFIX,
        "region": RAW_REGION,
        "required_tags": dict(EXPECTED_TAGS),
    }:
        raise AcquisitionError("acquisition receipt Raw location is wrong")
    if not isinstance(value["objects"], list) or not value["objects"]:
        raise AcquisitionError("acquisition receipt objects must be non-empty")
    objects: dict[str, AcquisitionObject] = {}
    previous = ""
    for item in value["objects"]:
        parsed = parse_acquisition_object(item)
        if parsed.relative_key <= previous:
            raise AcquisitionError("acquisition objects must be unique and sorted")
        objects[parsed.relative_key] = parsed
        previous = parsed.relative_key
    if set(objects) != expected_relative_keys:
        raise AcquisitionError("acquisition receipt does not exactly cover 31 Raw objects")
    total_bytes = sum(item.bytes for item in objects.values())
    expected_summary = {"object_count": len(objects), "total_bytes": total_bytes}
    if value["summary"] != expected_summary:
        raise AcquisitionError("acquisition receipt summary is inconsistent")
    if expected_total_bytes is not None and total_bytes != expected_total_bytes:
        raise AcquisitionError("acquisition receipt total bytes differ from frozen census")
    return value["source_manifest_sha256"], objects


def verify_acquisition_receipt_publication(
    receipt_path: Path,
    *,
    expected_sha256: str | None,
    expected_source_manifest_sha256: str,
    expected_relative_keys: set[str],
    expected_total_bytes: int | None = EXPECTED_TOTAL_BYTES,
) -> VerifiedAcquisitionReceipt:
    paths = _paths(receipt_path)
    with _open_directory(paths) as directory:
        if not _exists(directory, paths.marker):
            raise AcquisitionError("acquisition receipt is not committed")
        marker_bytes = _read_entry(directory, paths.marker)
        if not _exists(directory, paths.receipt):
            raise AcquisitionError("committed acquisition receipt payload is missing")
        receipt_bytes = _read_entry(directory, paths.receipt)
        digest = hashlib.sha256(receipt_bytes).hexdigest()
        if expected_sha256 is not None and digest != _sha256(
            expected_sha256, label="trusted acquisition receipt digest"
        ):
            raise AcquisitionError("acquisition receipt differs from its frozen digest")
        source_manifest_sha256, objects = _parse_receipt(
            receipt_bytes,
            expected_source_manifest_sha256=expected_source_manifest_sha256,
            expected_relative_keys=expected_relative_keys,
            expected_total_bytes=expected_total_bytes,
        )
        try:
            marker = json.loads(marker_bytes)
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
            raise AcquisitionError("acquisition commit marker is not JSON") from error
        expected_marker = _marker(paths.receipt, receipt_bytes)
        if marker != expected_marker or marker_bytes != _canonical_json_bytes(expected_marker):
            raise AcquisitionError("acquisition marker/payload binding is not exact")
        return VerifiedAcquisitionReceipt(
            receipt_path=paths.receipt,
            marker_path=paths.marker,
            receipt_bytes=receipt_bytes,
            marker_bytes=marker_bytes,
            receipt_sha256=digest,
            source_manifest_sha256=source_manifest_sha256,
            objects=MappingProxyType(objects),
        )


def _manifest_relative_keys(candidates: Iterable[Mapping[str, Any]]) -> set[str]:
    keys = {"CATALOG.csv"}
    for candidate in candidates:
        try:
            modalities = candidate["modalities"]
            for modality in ("ir069", "ir107", "vil"):
                keys.add(f"data/{modalities[modality]['file_name']}")
        except (KeyError, TypeError) as error:
            raise AcquisitionError("source manifest lost an HDF5 path") from error
    return {_canonical_relative_key(key) for key in keys}


@contextmanager
def _open_root(path: Path) -> Iterable[_OpenRoot]:
    root = Path(path)
    if root.is_symlink():
        raise AcquisitionError("local Raw root must not be a symlink")
    try:
        canonical = root.resolve(strict=True)
        descriptor = os.open(
            canonical, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        )
    except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
        raise AcquisitionError("local Raw root is not safely traversable") from error
    try:
        metadata = os.fstat(descriptor)
        opened = _OpenRoot(canonical, descriptor, metadata.st_dev, metadata.st_ino)
        yield opened
        path_stat = os.stat(canonical, follow_symlinks=False)
        descriptor_stat = os.fstat(descriptor)
        if (
            (path_stat.st_dev, path_stat.st_ino) != (opened.device, opened.inode)
            or (descriptor_stat.st_dev, descriptor_stat.st_ino)
            != (opened.device, opened.inode)
        ):
            raise AcquisitionError("local Raw root binding changed")
    finally:
        os.close(descriptor)


def _open_relative(root: _OpenRoot, relative_key: str) -> int:
    parts = PurePosixPath(_canonical_relative_key(relative_key)).parts
    parent = os.dup(root.descriptor)
    try:
        for component in parts[:-1]:
            next_descriptor = os.open(
                component,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=parent,
            )
            os.close(parent)
            parent = next_descriptor
        descriptor = os.open(
            parts[-1], os.O_RDONLY | os.O_NOFOLLOW, dir_fd=parent
        )
        metadata = os.fstat(descriptor)
        entry = os.stat(parts[-1], dir_fd=parent, follow_symlinks=False)
        if (
            not stat.S_ISREG(metadata.st_mode)
            or metadata.st_size <= 0
            or _stable(metadata) != _stable(entry)
        ):
            os.close(descriptor)
            raise AcquisitionError(f"local Raw object is not a stable file: {relative_key}")
        return descriptor
    except OSError as error:
        raise AcquisitionError(f"cannot safely open local Raw object: {relative_key}") from error
    finally:
        os.close(parent)


def _assert_exact_local_file_set(
    root: _OpenRoot,
    expected_relative_keys: set[str],
) -> None:
    """Reject omitted, extra, symlinked, or special local acquisition entries."""

    observed: set[str] = set()

    def visit(directory_descriptor: int, prefix: tuple[str, ...]) -> None:
        try:
            names = sorted(os.listdir(directory_descriptor))
        except OSError as error:
            raise AcquisitionError("cannot enumerate local Raw acquisition tree") from error
        for name in names:
            if name in {"", ".", ".."} or "/" in name or "\\" in name:
                raise AcquisitionError("local Raw tree contains a non-canonical entry")
            try:
                metadata = os.stat(
                    name,
                    dir_fd=directory_descriptor,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise AcquisitionError("local Raw entry changed during census") from error
            relative = "/".join((*prefix, name))
            if stat.S_ISREG(metadata.st_mode):
                observed.add(_canonical_relative_key(relative))
                continue
            if not stat.S_ISDIR(metadata.st_mode):
                raise AcquisitionError(
                    f"local Raw tree contains a symlink or special entry: {relative}"
                )
            try:
                child = os.open(
                    name,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=directory_descriptor,
                )
            except OSError as error:
                raise AcquisitionError(
                    f"cannot safely traverse local Raw directory: {relative}"
                ) from error
            try:
                visit(child, (*prefix, name))
            finally:
                os.close(child)

    visit(root.descriptor, ())
    if observed != expected_relative_keys:
        missing = sorted(expected_relative_keys - observed)
        extra = sorted(observed - expected_relative_keys)
        raise AcquisitionError(
            "local Raw tree does not contain the exact manifest object set; "
            f"missing={missing}, extra={extra}"
        )


def _hash_descriptor(descriptor: int) -> tuple[int, str]:
    before = os.fstat(descriptor)
    digest = hashlib.sha256()
    observed = 0
    while True:
        block = os.read(descriptor, READ_CHUNK_BYTES)
        if not block:
            break
        digest.update(block)
        observed += len(block)
    after = os.fstat(descriptor)
    os.lseek(descriptor, 0, os.SEEK_SET)
    if observed != before.st_size or _stable(before) != _stable(after):
        raise AcquisitionError("local Raw object changed during complete hash")
    return observed, digest.hexdigest()


def _utc_head_timestamp(value: Any) -> str:
    if not isinstance(value, datetime):
        raise AcquisitionError("upstream HEAD has no LastModified datetime")
    if value.tzinfo is None:
        raise AcquisitionError("upstream LastModified is timezone-naive")
    return value.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_s3_body(body: Any) -> tuple[int, str]:
    digest = hashlib.sha256()
    observed = 0
    try:
        while True:
            block = body.read(READ_CHUNK_BYTES)
            if not block:
                break
            if not isinstance(block, (bytes, bytearray)):
                raise AcquisitionError("S3 GET body returned non-bytes data")
            digest.update(block)
            observed += len(block)
    finally:
        close = getattr(body, "close", None)
        if close is not None:
            close()
    return observed, digest.hexdigest()


def _remote_current_census(
    raw_client: Any,
    *,
    expected_relative_keys: set[str],
    expected_total_bytes: int | None,
) -> Mapping[str, tuple[int, str, str]]:
    """List the complete current live Raw prefix and require the exact object set."""

    expected_keys = {RAW_KEY_PREFIX + key for key in expected_relative_keys}
    observed: dict[str, tuple[int, str, str]] = {}
    continuation_token: str | None = None
    seen_tokens: set[str] = set()
    while True:
        arguments: dict[str, Any] = {
            "Bucket": RAW_BUCKET,
            "Prefix": RAW_KEY_PREFIX,
            "MaxKeys": 1000,
            "ExpectedBucketOwner": EXPECTED_BUCKET_OWNER,
        }
        if continuation_token is not None:
            arguments["ContinuationToken"] = continuation_token
        response = raw_client.list_objects_v2(**arguments)
        contents = response.get("Contents", [])
        if not isinstance(contents, list):
            raise AcquisitionError("Raw ListObjectsV2 Contents is malformed")
        if response.get("KeyCount") != len(contents):
            raise AcquisitionError("Raw ListObjectsV2 KeyCount is inconsistent")
        for item in contents:
            if not isinstance(item, Mapping):
                raise AcquisitionError("Raw ListObjectsV2 entry is malformed")
            key = item.get("Key")
            size = item.get("Size")
            if (
                not isinstance(key, str)
                or not key.startswith(RAW_KEY_PREFIX)
                or key in observed
                or not isinstance(size, int)
                or isinstance(size, bool)
                or size <= 0
            ):
                raise AcquisitionError("Raw ListObjectsV2 identity is invalid")
            observed[key] = (
                size,
                _etag(item.get("ETag"), label="Raw listing"),
                _utc_head_timestamp(item.get("LastModified")),
            )
        truncated = response.get("IsTruncated")
        if not isinstance(truncated, bool):
            raise AcquisitionError("Raw ListObjectsV2 truncation state is missing")
        if not truncated:
            break
        next_token = response.get("NextContinuationToken")
        if (
            not isinstance(next_token, str)
            or not next_token
            or next_token in seen_tokens
        ):
            raise AcquisitionError("Raw ListObjectsV2 pagination is inconsistent")
        seen_tokens.add(next_token)
        continuation_token = next_token
    if set(observed) != expected_keys:
        missing = sorted(expected_keys - set(observed))
        extra = sorted(set(observed) - expected_keys)
        raise AcquisitionError(
            "canonical Raw prefix does not contain the exact manifest object set; "
            f"missing={missing}, extra={extra}"
        )
    if expected_total_bytes is not None and sum(
        identity[0] for identity in observed.values()
    ) != expected_total_bytes:
        raise AcquisitionError("canonical Raw prefix bytes differ from frozen census")
    return MappingProxyType(dict(sorted(observed.items())))


def _assert_receipt_versions_are_current(
    raw_client: Any,
    objects: Iterable[Mapping[str, Any]],
) -> None:
    """Recheck every current VersionId and tag set immediately before sealing."""

    for item in objects:
        relative_key = str(item["relative_key"])
        raw = item["raw"]
        source = item["source"]
        raw_key = str(raw["key"])
        head = raw_client.head_object(
            Bucket=RAW_BUCKET,
            Key=raw_key,
            ChecksumMode="ENABLED",
            ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
        )
        observed = (
            head.get("VersionId"),
            int(head.get("ContentLength", -1)),
            _etag(head.get("ETag"), label="Raw"),
            _checksum(head.get("ChecksumSHA256")),
            head.get("ChecksumType"),
            head.get("ServerSideEncryption"),
            {str(k): str(v) for k, v in head.get("Metadata", {}).items()},
        )
        expected = (
            raw["version_id"],
            item["bytes"],
            raw["etag"],
            raw["checksum_sha256"],
            raw["checksum_type"],
            raw["server_side_encryption"],
            {
                "source-bucket": source["bucket"],
                "source-bytes": str(item["bytes"]),
                "source-etag": source["etag"],
                "source-key": source["key"],
                "task": TASK_ID,
            },
        )
        if observed != expected:
            raise AcquisitionError(
                f"sealed Raw version is no longer current: {relative_key}"
            )
        tags_response = raw_client.get_object_tagging(
            Bucket=RAW_BUCKET,
            Key=raw_key,
            VersionId=raw["version_id"],
            ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
        )
        tag_set = tags_response.get("TagSet", [])
        tags = {
            str(tag.get("Key")): str(tag.get("Value")) for tag in tag_set
        }
        if tags != dict(EXPECTED_TAGS) or len(tag_set) != len(tags):
            raise AcquisitionError(
                f"sealed Raw version tags changed before commit: {relative_key}"
            )


def _verify_one(
    root: _OpenRoot,
    relative_key: str,
    *,
    source_client: Any,
    raw_client: Any,
) -> dict[str, Any]:
    descriptor = _open_relative(root, relative_key)
    try:
        local_bytes, local_sha256 = _hash_descriptor(descriptor)
    finally:
        os.close(descriptor)
    source_head = source_client.head_object(Bucket=SOURCE_BUCKET, Key=relative_key)
    source_bytes = int(source_head.get("ContentLength", -1))
    source_etag = _etag(source_head.get("ETag"), label="source")
    source_last_modified = _utc_head_timestamp(source_head.get("LastModified"))
    raw_key = RAW_KEY_PREFIX + relative_key
    head_args = {
        "Bucket": RAW_BUCKET,
        "Key": raw_key,
        "ChecksumMode": "ENABLED",
        "ExpectedBucketOwner": EXPECTED_BUCKET_OWNER,
    }
    raw_head = raw_client.head_object(**head_args)
    version_id = _version_id(raw_head.get("VersionId"))
    expected_metadata = {
        "source-bucket": SOURCE_BUCKET,
        "source-bytes": str(source_bytes),
        "source-etag": source_etag,
        "source-key": relative_key,
        "task": TASK_ID,
    }
    observed_metadata = {
        str(key): str(value) for key, value in raw_head.get("Metadata", {}).items()
    }
    if observed_metadata != expected_metadata:
        raise AcquisitionError(f"Raw provenance metadata differs: {relative_key}")
    raw_bytes = int(raw_head.get("ContentLength", -1))
    raw_etag = _etag(raw_head.get("ETag"), label="Raw")
    raw_checksum = _checksum(raw_head.get("ChecksumSHA256"))
    raw_checksum_type = raw_head.get("ChecksumType")
    if raw_checksum_type not in {"FULL_OBJECT", "COMPOSITE"}:
        raise AcquisitionError(f"Raw checksum type is invalid: {relative_key}")
    encryption = raw_head.get("ServerSideEncryption")
    if encryption != "AES256":
        raise AcquisitionError(f"Raw encryption is not AES256: {relative_key}")
    if local_bytes != source_bytes or local_bytes != raw_bytes:
        raise AcquisitionError(f"local/source/Raw byte counts differ: {relative_key}")
    response = raw_client.get_object(
        Bucket=RAW_BUCKET,
        Key=raw_key,
        VersionId=version_id,
        ChecksumMode="ENABLED",
        ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
    )
    get_identity = (
        response.get("VersionId"),
        int(response.get("ContentLength", -1)),
        _etag(response.get("ETag"), label="Raw GET"),
        _checksum(response.get("ChecksumSHA256")),
        response.get("ChecksumType"),
        response.get("ServerSideEncryption"),
        {str(k): str(v) for k, v in response.get("Metadata", {}).items()},
    )
    if get_identity != (
        version_id,
        raw_bytes,
        raw_etag,
        raw_checksum,
        raw_checksum_type,
        encryption,
        observed_metadata,
    ):
        raise AcquisitionError(f"Raw exact-VersionId GET identity differs: {relative_key}")
    get_bytes, get_sha256 = _read_s3_body(response["Body"])
    if get_bytes != local_bytes or get_sha256 != local_sha256:
        raise AcquisitionError(f"exact-VersionId GET differs from local Raw: {relative_key}")
    if raw_checksum_type == "FULL_OBJECT":
        independently_encoded = b64encode(bytes.fromhex(get_sha256)).decode("ascii")
        if raw_checksum != independently_encoded:
            raise AcquisitionError(
                f"Raw FULL_OBJECT checksum differs from complete GET: {relative_key}"
            )
    if relative_key == "CATALOG.csv" and local_sha256 != CATALOG_SHA256:
        raise AcquisitionError("local canonical CATALOG.csv digest drifted")
    tags_response = raw_client.get_object_tagging(
        Bucket=RAW_BUCKET,
        Key=raw_key,
        VersionId=version_id,
        ExpectedBucketOwner=EXPECTED_BUCKET_OWNER,
    )
    tags = {
        str(item.get("Key")): str(item.get("Value"))
        for item in tags_response.get("TagSet", [])
    }
    if tags != dict(EXPECTED_TAGS) or len(tags_response.get("TagSet", [])) != len(tags):
        raise AcquisitionError(f"Raw tags differ from Task 434 contract: {relative_key}")
    final_head = raw_client.head_object(**head_args, VersionId=version_id)
    final_identity = (
        final_head.get("VersionId"),
        int(final_head.get("ContentLength", -1)),
        _etag(final_head.get("ETag"), label="Raw"),
        _checksum(final_head.get("ChecksumSHA256")),
        final_head.get("ChecksumType"),
        final_head.get("ServerSideEncryption"),
        {str(k): str(v) for k, v in final_head.get("Metadata", {}).items()},
    )
    initial_identity = (
        version_id,
        raw_bytes,
        raw_etag,
        raw_checksum,
        raw_checksum_type,
        encryption,
        observed_metadata,
    )
    if final_identity != initial_identity:
        raise AcquisitionError(f"Raw exact version changed during readback: {relative_key}")
    current_head = raw_client.head_object(**head_args)
    current_identity = (
        current_head.get("VersionId"),
        int(current_head.get("ContentLength", -1)),
        _etag(current_head.get("ETag"), label="Raw"),
        _checksum(current_head.get("ChecksumSHA256")),
        current_head.get("ChecksumType"),
        current_head.get("ServerSideEncryption"),
        {str(k): str(v) for k, v in current_head.get("Metadata", {}).items()},
    )
    if current_identity != initial_identity:
        raise AcquisitionError(
            f"Raw VersionId is no longer the current live object: {relative_key}"
        )
    final_source_head = source_client.head_object(
        Bucket=SOURCE_BUCKET,
        Key=relative_key,
    )
    final_source_identity = (
        int(final_source_head.get("ContentLength", -1)),
        _etag(final_source_head.get("ETag"), label="source"),
        _utc_head_timestamp(final_source_head.get("LastModified")),
    )
    if final_source_identity != (source_bytes, source_etag, source_last_modified):
        raise AcquisitionError(f"upstream source changed during readback: {relative_key}")
    return {
        "relative_key": relative_key,
        "bytes": local_bytes,
        "sha256": local_sha256,
        "source": {
            "bucket": SOURCE_BUCKET,
            "key": relative_key,
            "etag": source_etag,
            "last_modified": source_last_modified,
        },
        "raw": {
            "bucket": RAW_BUCKET,
            "key": raw_key,
            "version_id": version_id,
            "etag": raw_etag,
            "checksum_sha256": raw_checksum,
            "checksum_type": raw_checksum_type,
            "server_side_encryption": encryption,
            "tags": dict(EXPECTED_TAGS),
        },
    }


def build_acquisition_receipt(
    manifest_path: Path,
    audit_path: Path,
    raw_root: Path,
    output_path: Path,
    *,
    source_client: Any,
    raw_client: Any,
    require_frozen_catalog: bool = True,
    expected_object_count: int = EXPECTED_OBJECT_COUNT,
    expected_total_bytes: int | None = EXPECTED_TOTAL_BYTES,
) -> dict[str, Any]:
    """Perform full exact-VersionId Raw readback and publish its receipt."""

    source_publication = verify_manifest_publication(
        manifest_path,
        audit_path,
        require_frozen_catalog=require_frozen_catalog,
    )
    relative_keys = _manifest_relative_keys(source_publication.candidates)
    if len(relative_keys) != expected_object_count:
        raise AcquisitionError(
            f"acquisition must cover {expected_object_count} objects; observed "
            f"{len(relative_keys)}"
        )
    paths = _paths(output_path)
    with _open_root(raw_root) as root:
        _assert_exact_local_file_set(root, relative_keys)
        initial_remote_census = _remote_current_census(
            raw_client,
            expected_relative_keys=relative_keys,
            expected_total_bytes=expected_total_bytes,
        )
        objects = [
            _verify_one(
                root,
                key,
                source_client=source_client,
                raw_client=raw_client,
            )
            for key in sorted(relative_keys)
        ]
        _assert_exact_local_file_set(root, relative_keys)
        final_remote_census = _remote_current_census(
            raw_client,
            expected_relative_keys=relative_keys,
            expected_total_bytes=expected_total_bytes,
        )
        if final_remote_census != initial_remote_census:
            raise AcquisitionError("canonical Raw prefix changed during full readback")
        _assert_receipt_versions_are_current(raw_client, objects)
    total_bytes = sum(int(item["bytes"]) for item in objects)
    if expected_total_bytes is not None and total_bytes != expected_total_bytes:
        raise AcquisitionError("local acquisition bytes differ from frozen census")
    source_manifest_sha256 = source_publication.audit["manifest_sha256"]
    value = {
        "schema_version": ACQUISITION_SCHEMA,
        "task": TASK_ID,
        "owner": "task-owner",
        "source_manifest_sha256": source_manifest_sha256,
        "source": {"bucket": SOURCE_BUCKET, "region": SOURCE_REGION},
        "raw": {
            "bucket": RAW_BUCKET,
            "expected_bucket_owner": EXPECTED_BUCKET_OWNER,
            "prefix": RAW_KEY_PREFIX,
            "region": RAW_REGION,
            "required_tags": dict(EXPECTED_TAGS),
        },
        "objects": objects,
        "summary": {"object_count": len(objects), "total_bytes": total_bytes},
    }
    receipt_bytes = _canonical_json_bytes(value)
    receipt_sha256 = hashlib.sha256(receipt_bytes).hexdigest()
    with _open_directory(paths) as directory:
        _commit(directory, receipt_bytes)
    verified = verify_acquisition_receipt_publication(
        output_path,
        expected_sha256=receipt_sha256,
        expected_source_manifest_sha256=source_manifest_sha256,
        expected_relative_keys=relative_keys,
        expected_total_bytes=expected_total_bytes,
    )
    return {
        "schema_version": ACQUISITION_SCHEMA,
        "receipt_file": verified.receipt_path.name,
        "commit_marker_file": verified.marker_path.name,
        "receipt_sha256": verified.receipt_sha256,
        "source_manifest_sha256": verified.source_manifest_sha256,
        "object_count": len(verified.objects),
        "total_bytes": sum(item.bytes for item in verified.objects.values()),
    }


def create_s3_clients(*, profile: str | None = None) -> tuple[Any, Any]:
    """Create anonymous upstream and signed canonical-Raw clients lazily."""

    try:
        import boto3  # type: ignore[import-not-found]
        from botocore import UNSIGNED  # type: ignore[import-not-found]
        from botocore.config import Config  # type: ignore[import-not-found]
    except ImportError as error:
        raise AcquisitionError(
            "boto3/botocore are required on the approved Task 434 worker"
        ) from error
    source = boto3.client(
        "s3", region_name=SOURCE_REGION, config=Config(signature_version=UNSIGNED)
    )
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    raw = session.client("s3", region_name=RAW_REGION)
    return source, raw
