"""Create and verify Task 434's immutable local Raw-object inventory.

The source manifest is the authority for the set of HDF5 objects.  This
module opens exactly those objects without following symlinks, hashes every
byte through stable descriptors, and publishes one canonical inventory plus a
create-only commit marker.  Consumers must verify the marker as well as the
payload; a payload left behind by an interrupted build is not published.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import stat
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any, Iterable, Mapping

from .acquisition import (
    AcquisitionError,
    parse_acquisition_object,
    verify_acquisition_receipt_publication,
)
from .config import CATALOG_BYTES, DATASET_NAME, MODALITIES, RAW_PREFIX
from .source import verify_manifest_publication


RAW_INVENTORY_SCHEMA = "task434-raw-inventory/2"
RAW_INVENTORY_PUBLICATION_PROTOCOL = (
    "task434-raw-inventory-create-only-commit-marker-v1"
)
RAW_INVENTORY_MARKER_SCHEMA = "1.0"
EXPECTED_RAW_OBJECT_COUNT = 30
# DATA_MANIFEST.md freezes 214,782,726,687 bytes for CATALOG.csv plus the 30
# referenced HDF5 files.  The catalog itself is 33,838,047 bytes.
EXPECTED_RAW_HDF5_BYTES = 214_748_888_640


class RawInventoryError(RuntimeError):
    """The Raw tree or inventory publication violates the frozen contract."""


@dataclass(frozen=True)
class RawInventoryEntry:
    file_name: str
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
class VerifiedRawInventoryPublication:
    inventory_path: Path
    marker_path: Path
    inventory_bytes: bytes
    marker_bytes: bytes
    inventory_sha256: str
    acquisition_receipt_sha256: str
    source_manifest_sha256: str
    entries: Mapping[str, RawInventoryEntry]


@dataclass(frozen=True)
class _PublicationPaths:
    directory: Path
    inventory: Path
    marker: Path


@dataclass(frozen=True)
class _OpenDirectory:
    paths: _PublicationPaths
    descriptor: int
    device: int
    inode: int


@dataclass(frozen=True)
class _OpenDatasetRoot:
    path: Path
    descriptor: int
    device: int
    inode: int


@dataclass(frozen=True)
class _LocalRawHash:
    file_name: str
    bytes: int
    sha256: str


def _canonical_json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _lowercase_sha256(value: Any, *, role: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        character not in "0123456789abcdef" for character in value
    ):
        raise RawInventoryError(f"{role} must be a lowercase SHA-256")
    return value


def _publication_paths(inventory_path: Path) -> _PublicationPaths:
    destination = Path(inventory_path)
    if ".." in destination.parts:
        raise RawInventoryError(
            "Task 434 Raw inventory destination must not contain '..' traversal"
        )
    if destination.name in {"", ".", ".."}:
        raise RawInventoryError("Task 434 Raw inventory destination has no filename")
    try:
        parent = destination.parent.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
        raise RawInventoryError(
            "Task 434 Raw inventory publication directory is not traversable"
        ) from error
    try:
        parent_stat = os.stat(parent, follow_symlinks=False)
    except OSError as error:
        raise RawInventoryError(
            "Task 434 Raw inventory publication directory vanished"
        ) from error
    if not stat.S_ISDIR(parent_stat.st_mode):
        raise RawInventoryError(
            "Task 434 Raw inventory publication parent is not a directory"
        )
    canonical = parent / destination.name
    return _PublicationPaths(
        directory=parent,
        inventory=canonical,
        marker=parent / f"{canonical.name}.commit.json",
    )


def _assert_publication_directory(directory: _OpenDirectory) -> None:
    try:
        path_stat = os.stat(directory.paths.directory, follow_symlinks=False)
        descriptor_stat = os.fstat(directory.descriptor)
    except OSError as error:
        raise RawInventoryError(
            "Task 434 Raw inventory publication directory binding was replaced"
        ) from error
    expected = (directory.device, directory.inode)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or not stat.S_ISDIR(descriptor_stat.st_mode)
        or (path_stat.st_dev, path_stat.st_ino) != expected
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected
    ):
        raise RawInventoryError(
            "Task 434 Raw inventory publication directory binding was replaced"
        )


@contextmanager
def _open_publication_directory(paths: _PublicationPaths) -> Iterable[_OpenDirectory]:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise RawInventoryError(
            "Task 434 Raw inventory publication requires O_DIRECTORY and O_NOFOLLOW"
        )
    try:
        descriptor = os.open(
            paths.directory,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise RawInventoryError(
            "cannot safely open Task 434 Raw inventory publication directory"
        ) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise RawInventoryError(
                "Task 434 Raw inventory publication parent is not a directory"
            )
        opened = _OpenDirectory(
            paths=paths,
            descriptor=descriptor,
            device=metadata.st_dev,
            inode=metadata.st_ino,
        )
        _assert_publication_directory(opened)
        yield opened
        _assert_publication_directory(opened)
    finally:
        os.close(descriptor)


def _entry_name(directory: _OpenDirectory, path: Path) -> str:
    if path.parent != directory.paths.directory or path.name in {"", ".", ".."}:
        raise RawInventoryError("Raw inventory publication escaped its frozen directory")
    return path.name


def _entry_exists(directory: _OpenDirectory, path: Path) -> bool:
    try:
        os.stat(
            _entry_name(directory, path),
            dir_fd=directory.descriptor,
            follow_symlinks=False,
        )
    except FileNotFoundError:
        return False
    except OSError as error:
        raise RawInventoryError("cannot inspect Raw inventory publication entry") from error
    return True


def _stable_signature(metadata: os.stat_result) -> tuple[int, ...]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_nlink,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _read_regular_entry(directory: _OpenDirectory, path: Path) -> bytes:
    _assert_publication_directory(directory)
    name = _entry_name(directory, path)
    try:
        descriptor = os.open(
            name,
            os.O_RDONLY | os.O_NOFOLLOW,
            dir_fd=directory.descriptor,
        )
    except OSError as error:
        raise RawInventoryError(f"cannot safely read Raw inventory file: {name}") from error
    try:
        before = os.fstat(descriptor)
        if not stat.S_ISREG(before.st_mode):
            raise RawInventoryError(f"Raw inventory file is not regular: {name}")
        chunks: list[bytes] = []
        observed = 0
        while True:
            block = os.read(descriptor, 1024 * 1024)
            if not block:
                break
            chunks.append(block)
            observed += len(block)
        after = os.fstat(descriptor)
        if (
            observed != before.st_size
            or _stable_signature(before) != _stable_signature(after)
        ):
            raise RawInventoryError(f"Raw inventory file changed while read: {name}")
        entry = os.stat(name, dir_fd=directory.descriptor, follow_symlinks=False)
        if _stable_signature(entry) != _stable_signature(after):
            raise RawInventoryError(f"Raw inventory file binding was replaced: {name}")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def _verify_exact_file(directory: _OpenDirectory, path: Path, content: bytes) -> None:
    if _read_regular_entry(directory, path) != content:
        raise RawInventoryError(
            f"refusing to overwrite conflicting Raw inventory file: {path.name}"
        )


def _fsync_directory(directory: _OpenDirectory) -> None:
    os.fsync(directory.descriptor)
    _assert_publication_directory(directory)


def _create_or_verify_file(
    directory: _OpenDirectory,
    destination: Path,
    content: bytes,
) -> None:
    """Create a file through a private inode, or accept exact prior bytes."""

    _assert_publication_directory(directory)
    if _entry_exists(directory, destination):
        _verify_exact_file(directory, destination, content)
        return
    descriptor = -1
    temporary_name = ""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW
    for _ in range(128):
        candidate = f".{destination.name}.{secrets.token_hex(16)}.tmp"
        try:
            descriptor = os.open(
                candidate,
                flags,
                0o600,
                dir_fd=directory.descriptor,
            )
        except FileExistsError:
            continue
        temporary_name = candidate
        break
    if descriptor < 0:
        raise RawInventoryError("could not allocate a private Raw inventory file")
    try:
        with os.fdopen(descriptor, "wb") as handle:
            descriptor = -1
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        _assert_publication_directory(directory)
        try:
            os.link(
                temporary_name,
                _entry_name(directory, destination),
                src_dir_fd=directory.descriptor,
                dst_dir_fd=directory.descriptor,
                follow_symlinks=False,
            )
        except FileExistsError:
            _verify_exact_file(directory, destination, content)
        else:
            _fsync_directory(directory)
    finally:
        if descriptor >= 0:
            os.close(descriptor)
        if temporary_name:
            try:
                os.unlink(temporary_name, dir_fd=directory.descriptor)
            except FileNotFoundError:
                pass
    _assert_publication_directory(directory)


def _marker_value(inventory_path: Path, inventory_bytes: bytes) -> dict[str, Any]:
    return {
        "schema_version": RAW_INVENTORY_MARKER_SCHEMA,
        "protocol": RAW_INVENTORY_PUBLICATION_PROTOCOL,
        "state": "COMMITTED",
        "inventory": {
            "file": inventory_path.name,
            "bytes": len(inventory_bytes),
            "sha256": hashlib.sha256(inventory_bytes).hexdigest(),
        },
    }


def _commit_publication(
    directory: _OpenDirectory,
    inventory_bytes: bytes,
    marker_bytes: bytes,
) -> None:
    paths = directory.paths
    _assert_publication_directory(directory)
    if _entry_exists(directory, paths.marker):
        _verify_exact_file(directory, paths.marker, marker_bytes)
        if not _entry_exists(directory, paths.inventory):
            raise RawInventoryError(
                "committed Task 434 Raw inventory is missing its bound payload"
            )
        _verify_exact_file(directory, paths.inventory, inventory_bytes)
        return
    if _entry_exists(directory, paths.inventory):
        _verify_exact_file(directory, paths.inventory, inventory_bytes)
    _create_or_verify_file(directory, paths.inventory, inventory_bytes)
    # The create-only marker is the publication linearization point.
    _create_or_verify_file(directory, paths.marker, marker_bytes)
    _verify_exact_file(directory, paths.inventory, inventory_bytes)
    _verify_exact_file(directory, paths.marker, marker_bytes)
    _fsync_directory(directory)


def _parse_inventory_bytes(
    inventory_bytes: bytes,
    *,
    expected_manifest_sha256: str,
    expected_acquisition_receipt_sha256: str,
    expected_files: set[str],
) -> tuple[str, str, dict[str, RawInventoryEntry]]:
    try:
        value = json.loads(inventory_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise RawInventoryError("Raw inventory is not canonical UTF-8 JSON") from error
    if _canonical_json_bytes(value) != inventory_bytes:
        raise RawInventoryError("Raw inventory is not in canonical JSON encoding")
    if not isinstance(value, dict) or set(value) != {
        "schema_version",
        "dataset",
        "canonical_raw_prefix",
        "acquisition_receipt_sha256",
        "source_manifest_sha256",
        "entries",
    }:
        raise RawInventoryError("Raw inventory has the wrong exact schema")
    if (
        value["schema_version"] != RAW_INVENTORY_SCHEMA
        or value["dataset"] != DATASET_NAME
        or value["canonical_raw_prefix"] != RAW_PREFIX
        or value["acquisition_receipt_sha256"]
        != expected_acquisition_receipt_sha256
        or value["source_manifest_sha256"] != expected_manifest_sha256
    ):
        raise RawInventoryError("Raw inventory identity does not match this generation run")
    if not isinstance(value["entries"], list) or not value["entries"]:
        raise RawInventoryError("Raw inventory entries must be a non-empty list")
    entries: dict[str, RawInventoryEntry] = {}
    previous = ""
    for item in value["entries"]:
        if not isinstance(item, dict) or set(item) != {
            "file_name",
            "bytes",
            "sha256",
            "source",
            "raw",
        }:
            raise RawInventoryError("Raw inventory entry has the wrong exact schema")
        file_name = item["file_name"]
        byte_count = item["bytes"]
        digest = item["sha256"]
        if (
            not isinstance(file_name, str)
            or not file_name
            or file_name <= previous
            or PurePosixPath(file_name).is_absolute()
            or PurePosixPath(file_name).as_posix() != file_name
            or any(part in {"", ".", ".."} for part in PurePosixPath(file_name).parts)
        ):
            raise RawInventoryError(
                "Raw inventory paths must be unique canonical sorted paths"
            )
        if (
            not isinstance(byte_count, int)
            or isinstance(byte_count, bool)
            or byte_count <= 0
        ):
            raise RawInventoryError(
                "Raw inventory byte counts must be positive integers"
            )
        try:
            acquisition_object = parse_acquisition_object(
                {
                    "relative_key": f"data/{file_name}",
                    "bytes": byte_count,
                    "sha256": digest,
                    "source": item["source"],
                    "raw": item["raw"],
                }
            )
        except AcquisitionError as error:
            raise RawInventoryError(
                "Raw inventory canonical acquisition identity is invalid"
            ) from error
        entries[file_name] = RawInventoryEntry(
            file_name=file_name,
            bytes=byte_count,
            sha256=acquisition_object.sha256,
            source_bucket=acquisition_object.source_bucket,
            source_key=acquisition_object.source_key,
            source_etag=acquisition_object.source_etag,
            source_last_modified=acquisition_object.source_last_modified,
            raw_bucket=acquisition_object.raw_bucket,
            raw_key=acquisition_object.raw_key,
            raw_version_id=acquisition_object.raw_version_id,
            raw_etag=acquisition_object.raw_etag,
            raw_checksum_sha256=acquisition_object.raw_checksum_sha256,
            raw_checksum_type=acquisition_object.raw_checksum_type,
            raw_server_side_encryption=acquisition_object.raw_server_side_encryption,
            raw_tags=acquisition_object.raw_tags,
        )
        previous = file_name
    if set(entries) != expected_files:
        raise RawInventoryError(
            "Raw inventory does not exactly cover manifest HDF5 objects"
        )
    return (
        value["source_manifest_sha256"],
        value["acquisition_receipt_sha256"],
        entries,
    )


def _verify_publication_locked(
    directory: _OpenDirectory,
    *,
    expected_sha256: str | None,
    expected_acquisition_receipt_sha256: str | None,
    expected_manifest_sha256: str,
    expected_files: set[str],
) -> VerifiedRawInventoryPublication:
    if expected_sha256 is None:
        raise RawInventoryError(
            "formal generation is disabled until FROZEN_RAW_INVENTORY_SHA256 is set"
        )
    trusted_sha256 = _lowercase_sha256(
        expected_sha256,
        role="trusted Raw inventory digest",
    )
    if expected_acquisition_receipt_sha256 is None:
        raise RawInventoryError(
            "formal generation is disabled until "
            "FROZEN_RAW_ACQUISITION_RECEIPT_SHA256 is set"
        )
    trusted_receipt_sha256 = _lowercase_sha256(
        expected_acquisition_receipt_sha256,
        role="trusted acquisition receipt digest",
    )
    paths = directory.paths
    if not _entry_exists(directory, paths.marker):
        raise RawInventoryError(
            "Task 434 Raw inventory payload is not published without a commit marker"
        )
    marker_bytes = _read_regular_entry(directory, paths.marker)
    if not _entry_exists(directory, paths.inventory):
        raise RawInventoryError(
            "committed Task 434 Raw inventory is missing its bound payload"
        )
    inventory_bytes = _read_regular_entry(directory, paths.inventory)
    inventory_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
    if inventory_sha256 != trusted_sha256:
        raise RawInventoryError("Raw inventory does not match its frozen SHA-256")
    source_manifest_sha256, acquisition_receipt_sha256, entries = _parse_inventory_bytes(
        inventory_bytes,
        expected_manifest_sha256=expected_manifest_sha256,
        expected_acquisition_receipt_sha256=trusted_receipt_sha256,
        expected_files=expected_files,
    )
    try:
        marker = json.loads(marker_bytes)
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError) as error:
        raise RawInventoryError("Raw inventory commit marker is not valid JSON") from error
    expected_marker = _marker_value(paths.inventory, inventory_bytes)
    if marker != expected_marker or marker_bytes != _canonical_json_bytes(expected_marker):
        raise RawInventoryError(
            "Raw inventory commit marker or payload binding is not exact"
        )
    return VerifiedRawInventoryPublication(
        inventory_path=paths.inventory,
        marker_path=paths.marker,
        inventory_bytes=inventory_bytes,
        marker_bytes=marker_bytes,
        inventory_sha256=inventory_sha256,
        acquisition_receipt_sha256=acquisition_receipt_sha256,
        source_manifest_sha256=source_manifest_sha256,
        entries=MappingProxyType(entries),
    )


def verify_raw_inventory_publication(
    inventory_path: Path,
    *,
    expected_sha256: str | None,
    expected_acquisition_receipt_sha256: str | None,
    expected_manifest_sha256: str,
    expected_files: set[str],
) -> VerifiedRawInventoryPublication:
    """Verify and return one descriptor-captured Raw inventory publication."""

    paths = _publication_paths(inventory_path)
    with _open_publication_directory(paths) as directory:
        return _verify_publication_locked(
            directory,
            expected_sha256=expected_sha256,
            expected_acquisition_receipt_sha256=expected_acquisition_receipt_sha256,
            expected_manifest_sha256=expected_manifest_sha256,
            expected_files=expected_files,
        )


def _assert_dataset_root(root: _OpenDatasetRoot) -> None:
    try:
        path_stat = os.stat(root.path, follow_symlinks=False)
        descriptor_stat = os.fstat(root.descriptor)
    except OSError as error:
        raise RawInventoryError("Task 434 dataset-root binding was replaced") from error
    expected = (root.device, root.inode)
    if (
        not stat.S_ISDIR(path_stat.st_mode)
        or not stat.S_ISDIR(descriptor_stat.st_mode)
        or (path_stat.st_dev, path_stat.st_ino) != expected
        or (descriptor_stat.st_dev, descriptor_stat.st_ino) != expected
    ):
        raise RawInventoryError("Task 434 dataset-root binding was replaced")


@contextmanager
def _open_dataset_root(dataset_root: Path) -> Iterable[_OpenDatasetRoot]:
    root = Path(dataset_root)
    if root.is_symlink():
        raise RawInventoryError("dataset root must not be a symlink")
    try:
        canonical = root.resolve(strict=True)
    except (FileNotFoundError, NotADirectoryError, RuntimeError, OSError) as error:
        raise RawInventoryError("Task 434 dataset root is not traversable") from error
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise RawInventoryError(
            "Task 434 Raw inventory requires O_DIRECTORY and O_NOFOLLOW"
        )
    try:
        descriptor = os.open(
            canonical,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
        )
    except OSError as error:
        raise RawInventoryError("cannot safely open Task 434 dataset root") from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISDIR(metadata.st_mode):
            raise RawInventoryError("Task 434 dataset root is not a directory")
        opened = _OpenDatasetRoot(
            path=canonical,
            descriptor=descriptor,
            device=metadata.st_dev,
            inode=metadata.st_ino,
        )
        _assert_dataset_root(opened)
        yield opened
        _assert_dataset_root(opened)
    finally:
        os.close(descriptor)


def _canonical_relative_path(file_name: str) -> tuple[str, ...]:
    if not isinstance(file_name, str):
        raise RawInventoryError(f"unsafe manifest HDF5 path: {file_name!r}")
    path = PurePosixPath(file_name)
    if (
        not file_name
        or "\\" in file_name
        or path.is_absolute()
        or path.as_posix() != file_name
        or any(part in {"", ".", ".."} for part in path.parts)
        or path.suffix != ".h5"
    ):
        raise RawInventoryError(f"unsafe manifest HDF5 path: {file_name!r}")
    return path.parts


def _stat_source_binding(
    root: _OpenDatasetRoot,
    parts: tuple[str, ...],
    *,
    file_name: str,
) -> os.stat_result:
    """Restat one complete no-follow path from the held dataset-root FD."""

    parent_descriptor = os.dup(root.descriptor)
    try:
        for component in parts[:-1]:
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=parent_descriptor,
                )
            except OSError as error:
                raise RawInventoryError(
                    f"Raw HDF5 path binding was replaced: {file_name}"
                ) from error
            os.close(parent_descriptor)
            parent_descriptor = next_descriptor
        try:
            return os.stat(
                parts[-1],
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
        except OSError as error:
            raise RawInventoryError(
                f"Raw HDF5 path binding was replaced: {file_name}"
            ) from error
    finally:
        os.close(parent_descriptor)


def _hash_source_object(root: _OpenDatasetRoot, file_name: str) -> _LocalRawHash:
    parts = _canonical_relative_path(file_name)
    parent_descriptor = os.dup(root.descriptor)
    file_descriptor = -1
    try:
        for component in parts[:-1]:
            try:
                next_descriptor = os.open(
                    component,
                    os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                    dir_fd=parent_descriptor,
                )
            except OSError as error:
                raise RawInventoryError(
                    f"cannot safely traverse Raw HDF5 path: {file_name}"
                ) from error
            os.close(parent_descriptor)
            parent_descriptor = next_descriptor
        try:
            entry_before_open = os.stat(
                parts[-1],
                dir_fd=parent_descriptor,
                follow_symlinks=False,
            )
            file_descriptor = os.open(
                parts[-1],
                os.O_RDONLY | os.O_NOFOLLOW,
                dir_fd=parent_descriptor,
            )
        except OSError as error:
            raise RawInventoryError(
                f"cannot safely open manifest-referenced HDF5 object: {file_name}"
            ) from error
        before = os.fstat(file_descriptor)
        if (
            not stat.S_ISREG(entry_before_open.st_mode)
            or not stat.S_ISREG(before.st_mode)
            or (entry_before_open.st_dev, entry_before_open.st_ino)
            != (before.st_dev, before.st_ino)
            or before.st_size <= 0
        ):
            raise RawInventoryError(
                f"manifest-referenced HDF5 object is not a non-empty regular file: {file_name}"
            )
        digest = hashlib.sha256()
        observed_bytes = 0
        while True:
            block = os.read(file_descriptor, 8 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
            observed_bytes += len(block)
        after = os.fstat(file_descriptor)
        entry_after_read = os.stat(
            parts[-1],
            dir_fd=parent_descriptor,
            follow_symlinks=False,
        )
        if (
            observed_bytes != before.st_size
            or _stable_signature(before) != _stable_signature(after)
            or _stable_signature(after) != _stable_signature(entry_after_read)
        ):
            raise RawInventoryError(
                f"manifest-referenced HDF5 object changed while hashing: {file_name}"
            )
        current_binding = _stat_source_binding(root, parts, file_name=file_name)
        if _stable_signature(current_binding) != _stable_signature(after):
            raise RawInventoryError(f"Raw HDF5 path binding was replaced: {file_name}")
        _assert_dataset_root(root)
        return _LocalRawHash(
            file_name=file_name,
            bytes=observed_bytes,
            sha256=digest.hexdigest(),
        )
    finally:
        if file_descriptor >= 0:
            os.close(file_descriptor)
        os.close(parent_descriptor)


def _manifest_requirements(candidates: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    requirements: dict[str, str] = {}
    for candidate in candidates:
        for modality in MODALITIES:
            try:
                file_name = candidate["modalities"][modality]["file_name"]
            except (KeyError, TypeError) as error:
                raise RawInventoryError(
                    "verified source manifest lost a modality HDF5 binding"
                ) from error
            _canonical_relative_path(file_name)
            prior = requirements.setdefault(file_name, modality)
            if prior != modality:
                raise RawInventoryError(
                    "one manifest HDF5 path is assigned to multiple modalities"
                )
    return requirements


def build_raw_inventory(
    manifest_path: Path,
    audit_path: Path,
    acquisition_receipt_path: Path,
    dataset_root: Path,
    output_path: Path,
    *,
    require_frozen_catalog: bool = True,
    expected_object_count: int = EXPECTED_RAW_OBJECT_COUNT,
    expected_total_bytes: int | None = EXPECTED_RAW_HDF5_BYTES,
) -> dict[str, Any]:
    """Hash the exact manifest object set and atomically publish its inventory.

    The non-production parameters exist for small local contract fixtures.
    The canonical CLI uses the frozen catalog, 30 objects, and exact aggregate
    byte count without exposing bypass flags.
    """

    paths = _publication_paths(output_path)
    with _open_publication_directory(paths) as publication_directory:
        source_publication = verify_manifest_publication(
            manifest_path,
            audit_path,
            require_frozen_catalog=require_frozen_catalog,
        )
        requirements = _manifest_requirements(source_publication.candidates)
        if len(requirements) != expected_object_count:
            raise RawInventoryError(
                "source manifest must reference exactly "
                f"{expected_object_count} unique HDF5 objects; observed {len(requirements)}"
            )
        receipt_relative_keys = {"CATALOG.csv"} | {
            f"data/{file_name}" for file_name in requirements
        }
        try:
            acquisition = verify_acquisition_receipt_publication(
                acquisition_receipt_path,
                expected_sha256=None,
                expected_source_manifest_sha256=source_publication.audit[
                    "manifest_sha256"
                ],
                expected_relative_keys=receipt_relative_keys,
                expected_total_bytes=(
                    EXPECTED_RAW_HDF5_BYTES + CATALOG_BYTES
                    if expected_total_bytes == EXPECTED_RAW_HDF5_BYTES
                    else None
                ),
            )
        except AcquisitionError as error:
            raise RawInventoryError(str(error)) from error
        local_entries: list[_LocalRawHash] = []
        with _open_dataset_root(dataset_root) as source_root:
            for file_name in sorted(requirements):
                local_entries.append(_hash_source_object(source_root, file_name))
        total_bytes = sum(entry.bytes for entry in local_entries)
        if expected_total_bytes is not None and total_bytes != expected_total_bytes:
            raise RawInventoryError(
                "manifest-referenced HDF5 aggregate size mismatch: expected "
                f"{expected_total_bytes}, observed {total_bytes}"
            )
        source_manifest_sha256 = source_publication.audit["manifest_sha256"]
        entries: list[dict[str, Any]] = []
        for local_entry in local_entries:
            receipt_entry = acquisition.objects[f"data/{local_entry.file_name}"]
            if (
                local_entry.bytes != receipt_entry.bytes
                or local_entry.sha256 != receipt_entry.sha256
            ):
                raise RawInventoryError(
                    "local HDF5 differs from exact-VersionId acquisition receipt: "
                    f"{local_entry.file_name}"
                )
            entries.append(
                {
                    "file_name": local_entry.file_name,
                    "bytes": local_entry.bytes,
                    "sha256": local_entry.sha256,
                    "source": {
                        "bucket": receipt_entry.source_bucket,
                        "key": receipt_entry.source_key,
                        "etag": receipt_entry.source_etag,
                        "last_modified": receipt_entry.source_last_modified,
                    },
                    "raw": {
                        "bucket": receipt_entry.raw_bucket,
                        "key": receipt_entry.raw_key,
                        "version_id": receipt_entry.raw_version_id,
                        "etag": receipt_entry.raw_etag,
                        "checksum_sha256": receipt_entry.raw_checksum_sha256,
                        "checksum_type": receipt_entry.raw_checksum_type,
                        "server_side_encryption": (
                            receipt_entry.raw_server_side_encryption
                        ),
                        "tags": dict(receipt_entry.raw_tags),
                    },
                }
            )
        value = {
            "schema_version": RAW_INVENTORY_SCHEMA,
            "dataset": DATASET_NAME,
            "canonical_raw_prefix": RAW_PREFIX,
            "acquisition_receipt_sha256": acquisition.receipt_sha256,
            "source_manifest_sha256": source_manifest_sha256,
            "entries": entries,
        }
        inventory_bytes = _canonical_json_bytes(value)
        inventory_sha256 = hashlib.sha256(inventory_bytes).hexdigest()
        marker_bytes = _canonical_json_bytes(
            _marker_value(paths.inventory, inventory_bytes)
        )
        _commit_publication(publication_directory, inventory_bytes, marker_bytes)
        verified = _verify_publication_locked(
            publication_directory,
            expected_sha256=inventory_sha256,
            expected_acquisition_receipt_sha256=acquisition.receipt_sha256,
            expected_manifest_sha256=source_manifest_sha256,
            expected_files=set(requirements),
        )
        return {
            "schema_version": RAW_INVENTORY_SCHEMA,
            "inventory_file": verified.inventory_path.name,
            "commit_marker_file": verified.marker_path.name,
            "inventory_sha256": verified.inventory_sha256,
            "acquisition_receipt_sha256": verified.acquisition_receipt_sha256,
            "source_manifest_sha256": verified.source_manifest_sha256,
            "object_count": len(verified.entries),
            "total_bytes": sum(entry.bytes for entry in verified.entries.values()),
        }
