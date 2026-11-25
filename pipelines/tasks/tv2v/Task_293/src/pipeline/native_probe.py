"""Local-only, read-only facts probe for five explicitly named native files."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterator

import h5py
import numpy as np


PROBE_SCHEMA = "task293-native-probe/1"
VIDEO_FILE_COUNT = 3
MAX_JSON_BYTES = 64 * 1024 * 1024
MAX_JSON_NODES = 1_000_000
HDF5_BLOCK_BYTES = 8 * 1024 * 1024
FFPROBE_TIMEOUT_SECONDS = 120.0
MAX_FFPROBE_OUTPUT_BYTES = 4 * 1024 * 1024
_VERSION_PATTERN = re.compile(
    r"^ffprobe version ([A-Za-z0-9][A-Za-z0-9.+~:_-]{0,127})(?:\s|$)"
)


class ProbeError(ValueError):
    """Expected fail-closed rejection with a path-safe public message."""


def _signature(value: os.stat_result) -> tuple[int, ...]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_nlink,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


@dataclass(frozen=True)
class InputFile:
    input_id: str
    declared_kind: str
    relative_path: str
    descriptor: int
    size_bytes: int
    sha256: str
    signature: tuple[int, ...]

    def public_record(self) -> dict[str, Any]:
        return {
            "input_id": self.input_id,
            "declared_kind": self.declared_kind,
            "relative_path": self.relative_path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class ExecutableIdentity:
    path: Path
    size_bytes: int
    sha256: str
    version: str
    signature: tuple[int, ...]

    def public_record(self) -> dict[str, Any]:
        return {
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
            "version": self.version,
        }


def _canonical_sha256(value: dict[str, Any]) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _safe_relative(value: str, *, label: str) -> Path:
    if not value or value != value.strip() or "\x00" in value:
        raise ProbeError(f"{label} must be a non-empty trimmed relative path")
    path = Path(value)
    if path.is_absolute() or value in {".", ".."} or ".." in path.parts:
        raise ProbeError(f"{label} must be a safe relative path below --raw-root")
    return path


def _open_raw_root(value: str | Path) -> int:
    if not all(hasattr(os, name) for name in ("O_DIRECTORY", "O_NOFOLLOW")):
        raise ProbeError("this platform cannot enforce the required path boundary")
    requested = Path(value)
    try:
        requested_facts = os.lstat(requested)
    except OSError as error:
        raise ProbeError("--raw-root is not an existing directory") from error
    if stat.S_ISLNK(requested_facts.st_mode):
        raise ProbeError("--raw-root must not be a symlink")
    try:
        resolved = requested.resolve(strict=True)
        descriptor = os.open(
            resolved,
            os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
        )
    except OSError as error:
        raise ProbeError("--raw-root is not a readable real directory") from error
    facts = os.fstat(descriptor)
    if not stat.S_ISDIR(facts.st_mode):
        os.close(descriptor)
        raise ProbeError("--raw-root must be a real directory")
    return descriptor


def _open_beneath(root_descriptor: int, relative: Path, *, label: str) -> int:
    current = os.dup(root_descriptor)
    try:
        for position, component in enumerate(relative.parts):
            final = position == len(relative.parts) - 1
            try:
                facts = os.stat(component, dir_fd=current, follow_symlinks=False)
            except OSError as error:
                raise ProbeError(f"{label} is missing below --raw-root") from error
            if stat.S_ISLNK(facts.st_mode):
                raise ProbeError(f"{label} must not traverse a symlink")
            if not final and not stat.S_ISDIR(facts.st_mode):
                raise ProbeError(f"{label} has a non-directory path component")
            flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
            flags |= os.O_NONBLOCK if final else os.O_DIRECTORY
            try:
                opened = os.open(component, flags, dir_fd=current)
            except OSError as error:
                raise ProbeError(f"{label} cannot be opened below --raw-root") from error
            os.close(current)
            current = opened
        facts = os.fstat(current)
        if not stat.S_ISREG(facts.st_mode) or facts.st_size <= 0:
            raise ProbeError(f"{label} must be a non-empty regular file")
        return current
    except Exception:
        os.close(current)
        raise


def _hash_descriptor(descriptor: int, *, label: str) -> tuple[int, str, tuple[int, ...]]:
    before = os.fstat(descriptor)
    digest = hashlib.sha256()
    offset = 0
    try:
        while block := os.pread(descriptor, 1024 * 1024, offset):
            digest.update(block)
            offset += len(block)
    except OSError as error:
        raise ProbeError(f"{label} could not be read for identity") from error
    after = os.fstat(descriptor)
    if _signature(before) != _signature(after) or offset != after.st_size:
        raise ProbeError(f"{label} changed while its identity was hashed")
    return after.st_size, digest.hexdigest(), _signature(after)


def _resolve_input(
    root_descriptor: int,
    value: str,
    *,
    input_id: str,
    declared_kind: str,
) -> InputFile:
    relative = _safe_relative(value, label=input_id)
    descriptor = _open_beneath(root_descriptor, relative, label=input_id)
    try:
        size, digest, signature = _hash_descriptor(descriptor, label=input_id)
        return InputFile(
            input_id=input_id,
            declared_kind=declared_kind,
            relative_path=relative.as_posix(),
            descriptor=descriptor,
            size_bytes=size,
            sha256=digest,
            signature=signature,
        )
    except Exception:
        os.close(descriptor)
        raise


def _ensure_unchanged(item: InputFile, root_descriptor: int) -> None:
    if _signature(os.fstat(item.descriptor)) != item.signature:
        raise ProbeError(f"{item.input_id} changed during the probe")
    reopened = _open_beneath(
        root_descriptor,
        Path(item.relative_path),
        label=item.input_id,
    )
    try:
        if _signature(os.fstat(reopened)) != item.signature:
            raise ProbeError(f"{item.input_id} pathname changed during the probe")
    finally:
        os.close(reopened)


def _read_json_input(item: InputFile) -> bytes:
    if item.size_bytes > MAX_JSON_BYTES:
        raise ProbeError("json_0 exceeds the fixed JSON safety limit")
    before = os.fstat(item.descriptor)
    try:
        payload = os.pread(item.descriptor, item.size_bytes + 1, 0)
    except OSError as error:
        raise ProbeError("json_0 could not be read") from error
    if len(payload) != item.size_bytes or _signature(before) != item.signature:
        raise ProbeError("json_0 changed while it was read")
    return payload


def _loads_unique_json(text: str, *, label: str) -> Any:
    def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ProbeError(f"{label} contains a duplicate JSON key")
            result[key] = value
        return result

    def reject_constant(_value: str) -> Any:
        raise ProbeError(f"{label} contains a non-finite JSON number")

    try:
        return json.loads(
            text,
            object_pairs_hook=unique_object,
            parse_constant=reject_constant,
        )
    except json.JSONDecodeError as error:
        raise ProbeError(f"{label} is not valid JSON") from error
    except RecursionError as error:
        raise ProbeError(f"{label} nesting is too deep") from error


def _assert_finite_json(value: Any, *, label: str) -> None:
    pending = [value]
    while pending:
        current = pending.pop()
        if isinstance(current, dict):
            pending.extend(current.values())
        elif isinstance(current, list):
            pending.extend(current)
        elif isinstance(current, float) and not math.isfinite(current):
            raise ProbeError(f"{label} contains a non-finite number")


def _pointer_token(value: str) -> str:
    return value.replace("~", "~0").replace("/", "~1")


def _json_tree(value: Any) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    pending: list[tuple[str, Any]] = [("", value)]
    while pending:
        path, current = pending.pop()
        if len(records) >= MAX_JSON_NODES:
            raise ProbeError("JSON tree exceeds the fixed node safety limit")
        if isinstance(current, dict):
            record = {"path": path, "type": "object", "member_count": len(current)}
            children = [
                (f"{path}/{_pointer_token(key)}", child)
                for key, child in current.items()
            ]
            pending.extend(reversed(children))
        elif isinstance(current, list):
            record = {"path": path, "type": "array", "element_count": len(current)}
            children = [(f"{path}/{index}", child) for index, child in enumerate(current)]
            pending.extend(reversed(children))
        elif isinstance(current, str):
            record = {
                "path": path,
                "type": "string",
                "utf8_bytes": len(current.encode("utf-8")),
            }
        elif isinstance(current, bool):
            record = {"path": path, "type": "boolean"}
        elif current is None:
            record = {"path": path, "type": "null"}
        elif isinstance(current, int):
            record = {"path": path, "type": "integer"}
        elif isinstance(current, float):
            record = {"path": path, "type": "number"}
        else:
            raise ProbeError("JSON tree contains an unsupported value type")
        records.append(record)
    return records


def _probe_json(item: InputFile) -> dict[str, Any]:
    payload = _read_json_input(item)
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ProbeError("json_0 is not UTF-8 JSON") from error
    value = _loads_unique_json(text, label="json_0")
    _assert_finite_json(value, label="json_0")
    tree = _json_tree(value)
    return {
        "input_id": item.input_id,
        "root_type": tree[0]["type"],
        "node_count": len(tree),
        "tree": tree,
    }


def _numeric_values_checked(value: Any, *, label: str) -> int:
    array = np.asarray(value)
    if array.dtype.fields:
        return sum(
            _numeric_values_checked(array[name], label=f"{label}.{name}")
            for name in array.dtype.names or ()
        )
    if np.issubdtype(array.dtype, np.inexact):
        try:
            finite = np.isfinite(array)
        except TypeError as error:
            raise ProbeError(f"{label} numeric finiteness cannot be evaluated") from error
        if not bool(np.all(finite)):
            raise ProbeError(f"{label} contains a non-finite numeric value")
        return int(array.size)
    if np.issubdtype(array.dtype, np.integer):
        return int(array.size)
    if array.dtype.kind == "O":
        checked = 0
        for index, item in enumerate(array.flat):
            if isinstance(item, np.ndarray):
                checked += _numeric_values_checked(item, label=f"{label}[{index}]")
            elif isinstance(item, (float, complex, np.inexact)):
                if not bool(np.isfinite(item)):
                    raise ProbeError(f"{label}[{index}] contains a non-finite value")
                checked += 1
            elif isinstance(item, (int, np.integer)) and not isinstance(item, bool):
                checked += 1
        return checked
    return 0


def _attribute_facts(owner: Any, *, owner_path: str) -> tuple[list[dict[str, Any]], int]:
    records: list[dict[str, Any]] = []
    checked = 0
    for name in sorted(owner.attrs.keys()):
        value = owner.attrs[name]
        array = np.asarray(value)
        observed = _numeric_values_checked(
            value,
            label=f"HDF5 attribute {owner_path}:{name}",
        )
        checked += observed
        records.append(
            {
                "name": name,
                "dtype": str(array.dtype),
                "shape": list(array.shape),
                "numeric_values_checked": observed,
            }
        )
    return records, checked


def _dataset_blocks(dataset: h5py.Dataset) -> Iterator[Any]:
    if dataset.shape is None or 0 in dataset.shape:
        return
    if dataset.shape == ():
        yield dataset[()]
        return
    maximum_elements = max(1, HDF5_BLOCK_BYTES // max(1, dataset.dtype.itemsize))
    trailing = 1
    split_axis: int | None = None
    split_length = 1
    for axis in range(len(dataset.shape) - 1, -1, -1):
        if trailing * dataset.shape[axis] > maximum_elements:
            split_axis = axis
            split_length = max(1, maximum_elements // trailing)
            break
        trailing *= dataset.shape[axis]
    if split_axis is None:
        yield dataset[...]
        return
    prefixes: Any = np.ndindex(dataset.shape[:split_axis]) if split_axis else [()]
    suffix = (slice(None),) * (len(dataset.shape) - split_axis - 1)
    for prefix in prefixes:
        for start in range(0, dataset.shape[split_axis], split_length):
            selection = prefix + (
                slice(start, min(dataset.shape[split_axis], start + split_length)),
            ) + suffix
            yield dataset[selection]


def _json_safe_option(value: Any) -> Any:
    if isinstance(value, np.generic):
        return _json_safe_option(value.item())
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ProbeError("HDF5 storage option contains a non-finite value")
        return value
    if isinstance(value, (tuple, list)):
        return [_json_safe_option(item) for item in value]
    encoded = repr(value).encode("utf-8", errors="replace")
    return {
        "type": type(value).__name__,
        "repr_sha256": hashlib.sha256(encoded).hexdigest(),
    }


def _object_address(value: Any) -> int:
    return int(h5py.h5o.get_info(value.id).addr)


def _storage_facts(dataset: h5py.Dataset) -> dict[str, Any]:
    layout_id = dataset.id.get_create_plist().get_layout()
    layout = {
        h5py.h5d.COMPACT: "compact",
        h5py.h5d.CONTIGUOUS: "contiguous",
        h5py.h5d.CHUNKED: "chunked",
        h5py.h5d.VIRTUAL: "virtual",
    }.get(layout_id, f"unknown-{layout_id}")
    offset = dataset.id.get_offset()
    return {
        "layout": layout,
        "chunks": None if dataset.chunks is None else list(dataset.chunks),
        "compression": dataset.compression,
        "compression_options": _json_safe_option(dataset.compression_opts),
        "shuffle": bool(dataset.shuffle),
        "fletcher32": bool(dataset.fletcher32),
        "scaleoffset": _json_safe_option(dataset.scaleoffset),
        "is_virtual": False,
        "external_file_count": 0,
        "allocated_bytes": int(dataset.id.get_storage_size()),
        "data_offset": None if offset is None else int(offset),
    }


def _probe_hdf5(item: InputFile) -> dict[str, Any]:
    backing = os.fdopen(os.dup(item.descriptor), "rb", closefd=True)
    try:
        handle = h5py.File(backing, "r")
    except (OSError, ValueError) as error:
        backing.close()
        raise ProbeError("hdf5_0 is not a readable HDF5 file") from error
    records: list[dict[str, Any]] = []
    numeric_checked = 0
    dataset_link_count = 0
    unique_dataset_addresses: set[int] = set()
    first_dataset_path: dict[int, str] = {}
    try:
        root = handle["/"]
        root_address = _object_address(root)
        attributes, observed = _attribute_facts(root, owner_path="/")
        numeric_checked += observed
        records.append(
            {
                "path": "/",
                "link_type": "root",
                "object_type": "group",
                "object_address": root_address,
                "same_object_as": None,
                "attributes_scanned_here": True,
                "attributes": attributes,
            }
        )
        first_object_path = {root_address: "/"}
        object_attributes = {root_address: attributes}
        expanded_groups = {root_address}
        pending: list[tuple[h5py.Group, str]] = [(root, "/")]
        link_count = 0
        while pending:
            group, group_path = pending.pop()
            children: list[tuple[h5py.Group, str]] = []
            for name in sorted(group.keys()):
                path = f"/{name}" if group_path == "/" else f"{group_path}/{name}"
                link = group.get(name, getlink=True)
                link_count += 1
                if isinstance(link, h5py.SoftLink):
                    raise ProbeError(f"HDF5 soft link rejected at {path}")
                if isinstance(link, h5py.ExternalLink):
                    raise ProbeError(f"HDF5 external link rejected at {path}")
                if not isinstance(link, h5py.HardLink):
                    raise ProbeError(f"unsupported HDF5 link type rejected at {path}")
                value = group[name]
                address = _object_address(value)
                same_object_as = first_object_path.get(address)
                if same_object_as is None:
                    first_object_path[address] = path
                    attributes, observed = _attribute_facts(value, owner_path=path)
                    object_attributes[address] = attributes
                    numeric_checked += observed
                else:
                    attributes = object_attributes[address]
                record: dict[str, Any] = {
                    "path": path,
                    "link_type": "hard",
                    "object_address": address,
                    "same_object_as": same_object_as,
                    "attributes_scanned_here": same_object_as is None,
                    "attributes": attributes,
                }
                if isinstance(value, h5py.Group):
                    scanned_here = address not in expanded_groups
                    record.update(
                        {
                            "object_type": "group",
                            "member_count": len(value),
                            "scanned_here": scanned_here,
                        }
                    )
                    if scanned_here:
                        expanded_groups.add(address)
                        children.append((value, path))
                elif isinstance(value, h5py.Dataset):
                    dataset_link_count += 1
                    if value.is_virtual:
                        raise ProbeError(f"virtual HDF5 dataset rejected at {path}")
                    if value.external:
                        raise ProbeError(f"external HDF5 dataset storage rejected at {path}")
                    scanned_here = address not in unique_dataset_addresses
                    dataset_checked = 0
                    if scanned_here:
                        unique_dataset_addresses.add(address)
                        first_dataset_path[address] = path
                        try:
                            for block in _dataset_blocks(value):
                                dataset_checked += _numeric_values_checked(
                                    block,
                                    label=f"HDF5 dataset {path}",
                                )
                        except ProbeError:
                            raise
                        except (OSError, RuntimeError, TypeError, ValueError) as error:
                            raise ProbeError(f"HDF5 dataset cannot be read at {path}") from error
                        numeric_checked += dataset_checked
                    record.update(
                        {
                            "object_type": "dataset",
                            "same_object_as": None if scanned_here else first_dataset_path[address],
                            "scanned_here": scanned_here,
                            "dtype": str(value.dtype),
                            "shape": None if value.shape is None else list(value.shape),
                            "maxshape": (
                                None
                                if value.maxshape is None
                                else [dimension for dimension in value.maxshape]
                            ),
                            "storage": _storage_facts(value),
                            "numeric_values_checked": dataset_checked,
                        }
                    )
                elif isinstance(value, h5py.Datatype):
                    record.update(
                        {"object_type": "named_datatype", "dtype": str(value.dtype)}
                    )
                else:
                    raise ProbeError(f"unsupported HDF5 object rejected at {path}")
                records.append(record)
            pending.extend(reversed(children))
        return {
            "input_id": item.input_id,
            "link_count": link_count,
            "dataset_link_count": dataset_link_count,
            "unique_dataset_object_count": len(unique_dataset_addresses),
            "numeric_values_checked": numeric_checked,
            "tree": records,
        }
    finally:
        handle.close()
        backing.close()


def _resolve_ffprobe(value: str) -> ExecutableIdentity:
    if not value or value != value.strip() or "\x00" in value:
        raise ProbeError("--ffprobe must name one executable")
    observed = shutil.which(value)
    if observed is None:
        raise ProbeError("--ffprobe executable was not found")
    path = Path(observed).resolve()
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    try:
        descriptor = os.open(path, flags)
    except OSError as error:
        raise ProbeError("--ffprobe is not a readable executable") from error
    try:
        facts = os.fstat(descriptor)
        if not stat.S_ISREG(facts.st_mode) or not os.access(path, os.X_OK):
            raise ProbeError("--ffprobe is not an executable regular file")
        size, digest, signature = _hash_descriptor(descriptor, label="ffprobe")
    finally:
        os.close(descriptor)
    try:
        result = subprocess.run(
            [str(path), "-version"],
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=FFPROBE_TIMEOUT_SECONDS,
            env={"LC_ALL": "C", "PATH": os.defpath},
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ProbeError("ffprobe version query failed") from error
    if result.returncode != 0 or len(result.stdout) > 64 * 1024:
        raise ProbeError("ffprobe version query failed")
    try:
        first_line = result.stdout.decode("utf-8").splitlines()[0]
    except (UnicodeDecodeError, IndexError) as error:
        raise ProbeError("ffprobe version output is invalid") from error
    match = _VERSION_PATTERN.match(first_line)
    if match is None:
        raise ProbeError("ffprobe version output is invalid")
    identity = ExecutableIdentity(path, size, digest, match.group(1), signature)
    _ensure_executable_unchanged(identity)
    return identity


def _ensure_executable_unchanged(identity: ExecutableIdentity) -> None:
    try:
        facts = os.stat(identity.path, follow_symlinks=False)
    except OSError as error:
        raise ProbeError("ffprobe executable changed during the probe") from error
    if stat.S_ISLNK(facts.st_mode) or _signature(facts) != identity.signature:
        raise ProbeError("ffprobe executable changed during the probe")


def _validate_ffprobe_numbers(payload: dict[str, Any], *, label: str) -> None:
    integer_fields = {
        "index",
        "width",
        "height",
        "start_pts",
        "duration_ts",
        "nb_frames",
        "nb_read_frames",
        "size",
        "bit_rate",
    }
    decimal_fields = {"start_time", "duration"}
    rational_fields = {"avg_frame_rate", "r_frame_rate", "time_base"}
    values: list[tuple[str, Any]] = []
    for section in [payload.get("format", {})] + list(payload.get("streams", [])):
        values.extend((name, section[name]) for name in section if name in integer_fields)
        values.extend((name, section[name]) for name in section if name in decimal_fields)
        values.extend((name, section[name]) for name in section if name in rational_fields)
    for name, value in values:
        if value is None or value == "N/A" or (name in rational_fields and value == "0/0"):
            continue
        if isinstance(value, bool):
            raise ProbeError(f"{label} {name} is not finite numeric data")
        try:
            if name in integer_fields:
                parsed = int(value)
                if isinstance(value, float) and not value.is_integer():
                    raise ValueError
            elif name in decimal_fields:
                parsed = float(value)
                if not math.isfinite(parsed):
                    raise ValueError
            else:
                Fraction(value)
        except (TypeError, ValueError, ZeroDivisionError, OverflowError) as error:
            raise ProbeError(f"{label} {name} is not finite numeric data") from error


def _probe_video(
    item: InputFile,
    *,
    video_ordinal: int,
    ffprobe: ExecutableIdentity,
) -> dict[str, Any]:
    entries = (
        "stream=index,codec_type,codec_name,profile,width,height,pix_fmt,"
        "avg_frame_rate,r_frame_rate,time_base,start_pts,start_time,duration_ts,"
        "duration,nb_frames,nb_read_frames:"
        "format=format_name,start_time,duration,size,bit_rate"
    )
    descriptor_path = f"/dev/fd/{item.descriptor}"
    if not Path("/dev/fd").is_dir():
        raise ProbeError("this platform cannot securely pass video descriptors")
    command = [
        str(ffprobe.path),
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-count_frames",
        "-show_entries",
        entries,
        "-of",
        "json",
        descriptor_path,
    ]
    try:
        result = subprocess.run(
            command,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            timeout=FFPROBE_TIMEOUT_SECONDS,
            pass_fds=(item.descriptor,),
            env={"LC_ALL": "C", "PATH": os.defpath},
        )
    except subprocess.TimeoutExpired as error:
        raise ProbeError(f"video_{video_ordinal} ffprobe timed out") from error
    except OSError as error:
        raise ProbeError(f"video_{video_ordinal} ffprobe could not execute") from error
    if result.returncode != 0:
        raise ProbeError(
            f"video_{video_ordinal} ffprobe failed with exit status {result.returncode}"
        )
    if len(result.stdout) > MAX_FFPROBE_OUTPUT_BYTES:
        raise ProbeError(f"video_{video_ordinal} ffprobe output exceeds safety limit")
    try:
        payload = _loads_unique_json(
            result.stdout.decode("utf-8"),
            label=f"video_{video_ordinal} ffprobe",
        )
    except UnicodeDecodeError as error:
        raise ProbeError(f"video_{video_ordinal} ffprobe output is not UTF-8") from error
    _assert_finite_json(payload, label=f"video_{video_ordinal} ffprobe")
    if not isinstance(payload, dict):
        raise ProbeError(f"video_{video_ordinal} ffprobe root is not an object")
    streams = payload.get("streams")
    format_facts = payload.get("format")
    if not isinstance(streams, list) or not isinstance(format_facts, dict):
        raise ProbeError(f"video_{video_ordinal} ffprobe facts are incomplete")
    if not all(isinstance(stream, dict) for stream in streams):
        raise ProbeError(f"video_{video_ordinal} ffprobe stream is not an object")
    video_stream_count = sum(stream.get("codec_type") == "video" for stream in streams)
    if video_stream_count == 0:
        raise ProbeError(f"video_{video_ordinal} has no ffprobe video stream")
    _validate_ffprobe_numbers(payload, label=f"video_{video_ordinal} ffprobe")
    reported_size = format_facts.get("size")
    if reported_size not in (None, "N/A") and int(reported_size) != item.size_bytes:
        raise ProbeError(f"video_{video_ordinal} ffprobe size differs from hashed input")
    return {
        "input_id": item.input_id,
        "video_ordinal": video_ordinal,
        "video_stream_count": video_stream_count,
        "ffprobe": payload,
    }


def build_probe_report(
    *,
    raw_root: str | Path,
    json_file: str,
    hdf5_file: str,
    video_files: list[str] | tuple[str, ...],
    ffprobe: str = "ffprobe",
) -> dict[str, Any]:
    if len(video_files) != VIDEO_FILE_COUNT:
        raise ProbeError("exactly three --video-file inputs are required")
    root_descriptor = _open_raw_root(raw_root)
    inputs: list[InputFile] = []
    try:
        inputs.append(
            _resolve_input(
                root_descriptor,
                json_file,
                input_id="json_0",
                declared_kind="json",
            )
        )
        inputs.append(
            _resolve_input(
                root_descriptor,
                hdf5_file,
                input_id="hdf5_0",
                declared_kind="hdf5",
            )
        )
        for index, value in enumerate(video_files):
            inputs.append(
                _resolve_input(
                    root_descriptor,
                    value,
                    input_id=f"video_{index}",
                    declared_kind="video",
                )
            )
        inode_keys = [(item.signature[0], item.signature[1]) for item in inputs]
        if len(set(inode_keys)) != len(inode_keys):
            raise ProbeError("each declared probe input must resolve to a distinct file")

        json_facts = _probe_json(inputs[0])
        hdf5_facts = _probe_hdf5(inputs[1])
        executable = _resolve_ffprobe(ffprobe)
        video_facts = [
            _probe_video(item, video_ordinal=index, ffprobe=executable)
            for index, item in enumerate(inputs[2:])
        ]
        for item in inputs:
            _ensure_unchanged(item, root_descriptor)
        _ensure_executable_unchanged(executable)

        report: dict[str, Any] = {
            "schema_version": PROBE_SCHEMA,
            "authoritative": False,
            "observed_scope": {
                "mode": "local_explicit_files_only",
                "input_file_count": len(inputs),
                "json_file_count": 1,
                "hdf5_file_count": 1,
                "video_file_count": VIDEO_FILE_COUNT,
                "video_identifiers": [f"video_{index}" for index in range(3)],
                "path_boundary": "regular non-symlink files below caller raw root",
            },
            "scan_coverage": {
                "input_identity": "complete size and SHA-256 for every declared file",
                "json": "complete unique-key parse, finite-number check, and type tree",
                "hdf5": (
                    "all reachable links and unique objects; all numeric dataset and "
                    "attribute values checked once per object"
                ),
                "videos": "selected ffprobe format/stream facts for all three files",
                "truncation": False,
            },
            "raw_facts": {
                "input_files": [item.public_record() for item in inputs],
                "json": json_facts,
                "hdf5": hdf5_facts,
                "videos": video_facts,
                "runtime_identity": {
                    "python": {
                        "implementation": platform.python_implementation(),
                        "version": platform.python_version(),
                    },
                    "numpy_version": np.__version__,
                    "h5py_version": h5py.__version__,
                    "hdf5_version": h5py.version.hdf5_version,
                    "ffprobe": executable.public_record(),
                },
            },
            "unknowns": [
                "canonical acquisition identity and AgiBotWorld-Beta provenance",
                "episode membership and selection",
                "camera view roles and cross-view synchronization",
                "timestamp units and cross-modal alignment",
                "issued-action, action-index, and annotation-end semantics",
                "end-effector or gripper eligibility",
                "global schema, access, license, and privacy disposition",
                "candidate eligibility, count, order, and split",
            ],
            "non_claims": [
                "This local-only report does not establish Beta provenance.",
                "This probe report is not a source_manifest.",
                "This probe report is not a candidate_inventory.",
                "This probe report does not establish formal readiness or eligibility.",
            ],
        }
        report["probe_report_sha256"] = _canonical_sha256(report)
        json.dumps(report, ensure_ascii=False, allow_nan=False)
        return report
    finally:
        for item in inputs:
            os.close(item.descriptor)
        os.close(root_descriptor)


def cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Local-only JSON/HDF5/video facts probe for Task 293"
    )
    parser.add_argument("--raw-root", required=True)
    parser.add_argument("--json-file", required=True)
    parser.add_argument("--hdf5-file", required=True)
    parser.add_argument("--video-file", action="append", default=[])
    parser.add_argument("--ffprobe", default="ffprobe")
    args = parser.parse_args(argv)
    try:
        report = build_probe_report(
            raw_root=args.raw_root,
            json_file=args.json_file,
            hdf5_file=args.hdf5_file,
            video_files=args.video_file,
            ffprobe=args.ffprobe,
        )
    except ProbeError as error:
        print(f"ERROR: {error}", file=os.sys.stderr)
        return 2
    except Exception as error:  # fail closed without exposing library paths
        print(
            f"ERROR: native probe failed closed ({type(error).__name__})",
            file=os.sys.stderr,
        )
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
    return 0
