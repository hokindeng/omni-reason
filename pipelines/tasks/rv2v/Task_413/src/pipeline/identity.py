"""Canonical JSON and byte identities used by builder and census."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import h5py
import numpy as np


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(value)).hexdigest()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_attr(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    return value


def _dataset_chunks(dataset: h5py.Dataset, target_bytes: int = 4 * 1024 * 1024) -> Iterable[np.ndarray]:
    if dataset.ndim == 0:
        yield np.asarray(dataset[()])
        return
    if dataset.shape[0] == 0:
        yield np.asarray(dataset[...])
        return
    per_row = max(1, int(np.prod(dataset.shape[1:], dtype=np.int64))) * max(1, dataset.dtype.itemsize)
    rows = max(1, target_bytes // per_row)
    for start in range(0, dataset.shape[0], rows):
        yield np.asarray(dataset[start : min(dataset.shape[0], start + rows)])


def hdf5_member_sha256(group: h5py.Group) -> str:
    """Hash a complete HDF5 member without relying on file layout/compression."""

    digest = hashlib.sha256()

    def visit(name: str, obj: h5py.Group | h5py.Dataset) -> None:
        kind = "group" if isinstance(obj, h5py.Group) else "dataset"
        digest.update(canonical_json_bytes({"path": name, "kind": kind}))
        attrs = {str(key): _json_attr(obj.attrs[key]) for key in sorted(obj.attrs)}
        digest.update(canonical_json_bytes(attrs))
        if isinstance(obj, h5py.Dataset):
            digest.update(canonical_json_bytes({"dtype": obj.dtype.str, "shape": list(obj.shape)}))
            for array in _dataset_chunks(obj):
                contiguous = np.ascontiguousarray(array)
                digest.update(contiguous.tobytes(order="C"))

    visit(".", group)
    group.visititems(visit)
    return digest.hexdigest()


def write_json_create_only(path: Path, value: Any, *, sort_keys: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, sort_keys=sort_keys, indent=2) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(data)
