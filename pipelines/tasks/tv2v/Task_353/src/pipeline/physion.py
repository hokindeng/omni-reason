"""Strict reader for the official tdw_physics HDF5 layout."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path
from pathlib import PurePosixPath
from typing import Iterable

import h5py
import numpy as np
from PIL import Image

from .config import RAW_PREFIX, SPLIT_OFFSETS, SPLIT_ORDER, TASK_ID, TASK_NAME


@dataclass(frozen=True)
class Candidate:
    path: Path
    split: str
    relative_path: str
    source_sha256: str
    index_in_split: int

    @property
    def sample_id(self) -> str:
        number = SPLIT_OFFSETS[self.split] + self.index_in_split
        return f"{TASK_ID}_{TASK_NAME}_{number:09d}"

    @property
    def source_uri(self) -> str:
        normalized = self.relative_path.replace("\\", "/")
        return f"{RAW_PREFIX}/hdf5/{self.split}/{normalized}"


@dataclass
class Trial:
    rgb_frames: list[np.ndarray]
    id_frames: list[np.ndarray]
    object_ids: np.ndarray
    chain_object_ids: list[int]
    segmentation_colors: np.ndarray
    rotations: np.ndarray
    angular_velocities: np.ndarray


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _validate_relative_path(value: object) -> str:
    if not isinstance(value, str) or not value.endswith(".hdf5"):
        raise ValueError("inventory relative_path must name an .hdf5 member")
    path = PurePosixPath(value)
    if path.is_absolute() or ".." in path.parts or not path.parts:
        raise ValueError(f"unsafe inventory relative_path: {value!r}")
    return path.as_posix()


def _discover_from_inventory(
    raw_root: Path, splits: set[str], source_inventory: Path
) -> list[Candidate]:
    payload = json.loads(source_inventory.read_text(encoding="utf-8"))
    if payload.get("schema") != "task-353-source-inventory/1":
        raise ValueError("unsupported Task_353 source inventory schema")
    members = payload.get("members")
    if not isinstance(members, list):
        raise ValueError("source inventory members must be a list")

    indices: dict[str, set[int]] = {split: set() for split in SPLIT_ORDER}
    paths: dict[str, set[str]] = {split: set() for split in SPLIT_ORDER}
    retained_paths: dict[str, set[str]] = {split: set() for split in SPLIT_ORDER}
    result: list[Candidate] = []
    for member in members:
        if not isinstance(member, dict):
            raise ValueError("source inventory member must be an object")
        split = member.get("split")
        if split not in SPLIT_ORDER:
            raise ValueError(f"unsupported inventory split: {split!r}")
        relative_path = _validate_relative_path(member.get("relative_path"))
        index = member.get("index_in_split")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            raise ValueError("inventory index_in_split must be a non-negative integer")
        if index in indices[split]:
            raise ValueError(f"duplicate inventory index for {split}: {index}")
        if relative_path in paths[split]:
            raise ValueError(f"duplicate inventory path for {split}: {relative_path}")
        indices[split].add(index)
        paths[split].add(relative_path)

        retained = member.get("retained", False)
        if not isinstance(retained, bool):
            raise ValueError("inventory retained flag must be boolean")
        if not retained or split not in splits:
            continue
        expected_sha256 = member.get("sha256")
        if (
            not isinstance(expected_sha256, str)
            or len(expected_sha256) != 64
            or any(char not in "0123456789abcdef" for char in expected_sha256)
        ):
            raise ValueError(f"retained inventory member lacks lowercase SHA-256: {relative_path}")
        path = raw_root / split / Path(*PurePosixPath(relative_path).parts)
        if not path.is_file():
            raise ValueError(f"retained inventory member is missing locally: {path}")
        actual_sha256 = sha256_file(path)
        if actual_sha256 != expected_sha256:
            raise ValueError(f"inventory SHA-256 mismatch: {relative_path}")
        retained_paths[split].add(relative_path)
        result.append(
            Candidate(
                path=path,
                split=split,
                relative_path=relative_path,
                source_sha256=actual_sha256,
                index_in_split=index,
            )
        )

    for split in splits:
        if not indices[split]:
            raise ValueError(f"source inventory has no members for requested split: {split}")
        expected = set(range(len(indices[split])))
        if indices[split] != expected:
            raise ValueError(f"source inventory indices are not contiguous for split: {split}")
        split_root = raw_root / split
        local_paths = (
            {
                item.relative_to(split_root).as_posix()
                for item in split_root.rglob("*.hdf5")
                if item.is_file()
            }
            if split_root.is_dir()
            else set()
        )
        if local_paths != retained_paths[split]:
            raise ValueError(
                f"local retained set differs from source inventory for {split}: "
                f"local={len(local_paths)} inventory={len(retained_paths[split])}"
            )
    return sorted(result, key=lambda item: (SPLIT_ORDER.index(item.split), item.index_in_split))


def discover_candidates(
    raw_root: Path, splits: Iterable[str], source_inventory: Path | None = None
) -> list[Candidate]:
    requested_splits = set(splits)
    if source_inventory is not None:
        return _discover_from_inventory(raw_root, requested_splits, source_inventory)
    result: list[Candidate] = []
    for split in SPLIT_ORDER:
        if split not in requested_splits:
            continue
        split_root = raw_root / split
        if not split_root.is_dir():
            raise ValueError(f"missing split directory: {split_root}")
        paths = sorted(
            (item for item in split_root.rglob("*.hdf5") if item.is_file()),
            key=lambda item: item.relative_to(split_root).as_posix(),
        )
        for index, path in enumerate(paths):
            result.append(
                Candidate(
                    path=path,
                    split=split,
                    relative_path=path.relative_to(split_root).as_posix(),
                    source_sha256=sha256_file(path),
                    index_in_split=index,
                )
            )
    return result


def _decode_image(dataset: h5py.Dataset) -> np.ndarray:
    value = dataset[()]
    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, np.void):
        payload = bytes(value)
    else:
        payload = np.asarray(value, dtype=np.uint8).tobytes()
    with Image.open(io.BytesIO(payload)) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8)


def _read_id_array(group: h5py.Group, key: str) -> list[int]:
    if key not in group:
        return []
    return [int(value) for value in np.asarray(group[key][()]).reshape(-1)]


def _chain_ids(static: h5py.Group, object_ids: np.ndarray) -> list[int]:
    probe_ids = _read_id_array(static, "probe_id")
    target_ids = _read_id_array(static, "target_id")
    if len(probe_ids) != 1 or len(target_ids) != 1:
        raise ValueError("trial must declare exactly one probe_id and target_id")
    probe_id = probe_ids[0]
    target_id = target_ids[0]

    middle_array = (
        np.asarray(static["middle_objects"][()]).reshape(-1)
        if "middle_objects" in static
        else np.asarray([], dtype=object)
    )
    if np.issubdtype(middle_array.dtype, np.integer):
        middle_ids = [int(value) for value in middle_array]
    else:
        # The official Dominoes release stores model-name labels (for example b"cube")
        # in middle_objects, not IDs. Creation order is zone, target, probe, then the
        # declared number of middle objects; infer their IDs from that documented layout.
        object_id_list = [int(value) for value in object_ids]
        try:
            start = object_id_list.index(probe_id) + 1
        except ValueError as error:
            raise ValueError("probe_id is absent from static/object_ids") from error
        removed_middle = (
            bool(np.asarray(static["remove_middle"][()]).item())
            if "remove_middle" in static
            else False
        )
        middle_count = len(middle_array) - int(removed_middle)
        if middle_count < 0:
            raise ValueError("remove_middle is true without a declared middle object")
        stop = start + middle_count
        middle_ids = object_id_list[start:stop]
        if len(middle_ids) != middle_count:
            raise ValueError("middle object labels exceed the available object ID layout")
        if target_id in middle_ids:
            raise ValueError("inferred middle object IDs overlap target_id")

    ordered: list[int] = []
    for object_id in [probe_id, *middle_ids, target_id]:
        if object_id not in ordered:
            ordered.append(object_id)
    if len(ordered) < 2:
        raise ValueError("trial has fewer than two declared chain objects")
    return ordered


def _require_dataset(group: h5py.Group, *names: str) -> h5py.Dataset:
    for name in names:
        if name in group and isinstance(group[name], h5py.Dataset):
            return group[name]
    raise ValueError(f"missing required dataset; tried {', '.join(names)}")


def load_trial(path: Path) -> Trial:
    with h5py.File(path, "r") as h5:
        if "static" not in h5 or "frames" not in h5:
            raise ValueError("HDF5 must contain static and frames groups")
        static = h5["static"]
        frames = h5["frames"]
        object_ids = np.asarray(_require_dataset(static, "object_ids")[()], dtype=np.int64).reshape(-1)
        colors = np.asarray(
            _require_dataset(static, "object_segmentation_colors", "segmentation_colors")[()],
            dtype=np.uint8,
        )
        if colors.shape != (len(object_ids), 3):
            raise ValueError("segmentation colors must align with static/object_ids")
        chain_ids = _chain_ids(static, object_ids)
        missing = sorted(set(chain_ids) - set(int(value) for value in object_ids))
        if missing:
            raise ValueError(f"declared chain objects missing from object_ids: {missing}")

        frame_keys = sorted(frames.keys(), key=lambda value: int(value))
        if not frame_keys:
            raise ValueError("trial has no frames")
        rgb_frames: list[np.ndarray] = []
        id_frames: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        angular_velocities: list[np.ndarray] = []
        expected_shape: tuple[int, int, int] | None = None
        for frame_key in frame_keys:
            frame = frames[frame_key]
            if "images" not in frame or "objects" not in frame:
                raise ValueError(f"frame {frame_key} is missing images or objects")
            rgb = _decode_image(_require_dataset(frame["images"], "_img"))
            ids = _decode_image(_require_dataset(frame["images"], "_id"))
            if rgb.shape != ids.shape or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError(f"frame {frame_key} RGB/ID geometry mismatch")
            if expected_shape is None:
                expected_shape = rgb.shape
            if rgb.shape != expected_shape:
                raise ValueError("frame geometry changes within a trial")
            objects = frame["objects"]
            rotation = np.asarray(_require_dataset(objects, "rotations")[()], dtype=np.float64)
            angular = np.asarray(
                _require_dataset(objects, "angular_velocities", "angular_velocity")[()],
                dtype=np.float64,
            )
            if rotation.shape != (len(object_ids), 4):
                raise ValueError("rotations must have shape (num_objects, 4)")
            if angular.shape != (len(object_ids), 3):
                raise ValueError("angular velocities must have shape (num_objects, 3)")
            rgb_frames.append(rgb)
            id_frames.append(ids)
            rotations.append(rotation)
            angular_velocities.append(angular)

    return Trial(
        rgb_frames=rgb_frames,
        id_frames=id_frames,
        object_ids=object_ids,
        chain_object_ids=chain_ids,
        segmentation_colors=colors,
        rotations=np.stack(rotations),
        angular_velocities=np.stack(angular_velocities),
    )
