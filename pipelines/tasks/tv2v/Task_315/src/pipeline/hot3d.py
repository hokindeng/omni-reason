"""Frozen HOT3D-Clips inventory, tar, RLE, and GLB readers.

This module deliberately never opens hand annotations or the per-clip hand-shape
profile. Task 315 is object-only.
"""

from __future__ import annotations

import hashlib
import json
import struct
import tarfile
from collections.abc import Iterator
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Any

import cv2
import numpy as np

from .config import (
    CLIP_DEFINITIONS_SHA256,
    CLIP_SPLITS_SHA256,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    MAX_MESH_EDGES,
    RGB_STREAM,
    SOURCE_FRAME_COUNT,
    TRAIN_ARIA_CLIP_COUNT,
    TRAIN_ARIA_PARTICIPANT_COUNT,
    TRAIN_ARIA_SEQUENCE_COUNT,
)


class ClipExcluded(RuntimeError):
    """A deterministic source defect makes the whole clip ineligible."""

    def __init__(self, reason: str, detail: str):
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    clip_id: int
    participant_id: str
    sequence_id: str
    first_timestamp_ns: int
    last_timestamp_ns: int
    rgb_timestamps_ns: tuple[int, ...]

    @property
    def archive_name(self) -> str:
        return f"train_aria/clip-{self.clip_id:06d}.tar"


def _read_frozen_json(path: Path, expected_sha256: str) -> Any:
    payload = path.read_bytes()
    observed = hashlib.sha256(payload).hexdigest()
    if observed != expected_sha256:
        raise ValueError(f"frozen source digest mismatch for {path}: {observed}")
    return json.loads(payload)


def load_source_candidates(source_root: str | Path) -> list[Candidate]:
    root = Path(source_root)
    splits = _read_frozen_json(root / "clip_splits.json", CLIP_SPLITS_SHA256)
    definitions = _read_frozen_json(
        root / "clip_definitions.json", CLIP_DEFINITIONS_SHA256
    )
    unsorted: list[Candidate] = []
    clip_ids = splits["train"]["Aria"]
    if len(clip_ids) != TRAIN_ARIA_CLIP_COUNT or len(set(clip_ids)) != len(clip_ids):
        raise ValueError("frozen train/Aria clip count or uniqueness mismatch")
    for clip_id_value in clip_ids:
        clip_id = int(clip_id_value)
        definition = definitions[str(clip_id)]
        if definition["device"] != "Aria":
            raise ValueError(f"non-Aria device in train/Aria: {clip_id}")
        timestamps = definition["per_frame_timestamps_ns"]
        if len(timestamps) != SOURCE_FRAME_COUNT:
            raise ValueError(f"clip definition does not contain 150 frames: {clip_id}")
        if any(set(item) != {"1201-1", "1201-2", RGB_STREAM} for item in timestamps):
            raise ValueError(f"unexpected stream set in clip definition: {clip_id}")
        sequence_id = definition["sequence_id"]
        rgb_timestamps = tuple(int(item[RGB_STREAM]) for item in timestamps)
        unsorted.append(
            Candidate(
                ordinal=-1,
                clip_id=clip_id,
                participant_id=sequence_id.split("_", 1)[0],
                sequence_id=sequence_id,
                first_timestamp_ns=rgb_timestamps[0],
                last_timestamp_ns=rgb_timestamps[-1],
                rgb_timestamps_ns=rgb_timestamps,
            )
        )
    ordered = sorted(
        unsorted,
        key=lambda item: (
            item.participant_id,
            item.sequence_id,
            item.first_timestamp_ns,
            item.clip_id,
        ),
    )
    candidates = [
        Candidate(
            ordinal=index,
            clip_id=item.clip_id,
            participant_id=item.participant_id,
            sequence_id=item.sequence_id,
            first_timestamp_ns=item.first_timestamp_ns,
            last_timestamp_ns=item.last_timestamp_ns,
            rgb_timestamps_ns=item.rgb_timestamps_ns,
        )
        for index, item in enumerate(ordered)
    ]
    if len({item.sequence_id for item in candidates}) != TRAIN_ARIA_SEQUENCE_COUNT:
        raise ValueError("frozen source-sequence census mismatch")
    if len({item.participant_id for item in candidates}) != TRAIN_ARIA_PARTICIPANT_COUNT:
        raise ValueError("frozen participant census mismatch")
    return candidates


def _read_json(archive: tarfile.TarFile, name: str) -> Any:
    source = archive.extractfile(name)
    if source is None:
        raise ClipExcluded("missing_archive_member", name)
    return json.load(source)


def validate_archive_members(archive: tarfile.TarFile) -> None:
    expected_suffixes = {
        "cameras.json",
        "hand_crops.json",
        "hands.json",
        "image_1201-1.jpg",
        "image_1201-2.jpg",
        f"image_{RGB_STREAM}.jpg",
        "info.json",
        "objects.json",
    }
    per_frame: dict[int, set[str]] = {
        index: set() for index in range(SOURCE_FRAME_COUNT)
    }
    extras: set[str] = set()
    seen_names: set[str] = set()
    for member in archive.getmembers():
        pure = PurePosixPath(member.name)
        if pure.is_absolute() or ".." in pure.parts or not member.isfile():
            raise ClipExcluded("unsafe_archive_member", member.name)
        if member.name in seen_names:
            raise ClipExcluded("duplicate_archive_member", member.name)
        seen_names.add(member.name)
        if member.name == "__hand_shapes.json__":
            extras.add(member.name)
            continue
        prefix, separator, suffix = member.name.partition(".")
        if not separator or not prefix.isdigit() or len(prefix) != 6:
            raise ClipExcluded("unexpected_archive_member", member.name)
        index = int(prefix)
        if index not in per_frame:
            raise ClipExcluded("unexpected_frame_index", member.name)
        per_frame[index].add(suffix)
    if extras != {"__hand_shapes.json__"}:
        raise ClipExcluded("unexpected_archive_extras", repr(sorted(extras)))
    malformed = {
        index: sorted(expected_suffixes - members)
        for index, members in per_frame.items()
        if members != expected_suffixes
    }
    if malformed:
        raise ClipExcluded("incomplete_archive_frames", repr(malformed))


@dataclass(frozen=True)
class ClipFacts:
    participant_id: str
    sequence_id: str
    first_timestamp_ns: int
    last_timestamp_ns: int
    object_ids: tuple[str, ...]
    object_bop_ids: tuple[int, ...]
    selection_metrics: dict[str, Any]


def inspect_clip(archive_path: str | Path, candidate: Candidate) -> ClipFacts:
    object_sets: list[tuple[str, ...]] = []
    bop_ids: set[int] = set()
    timestamps: list[int] = []
    modal_ratios: list[float] = []
    modal_areas: list[int] = []
    amodal_areas: list[int] = []
    boundary_observations = 0
    visibility_by_identity: dict[str, list[bool]] = {}
    translations_by_identity: dict[str, list[np.ndarray]] = {}
    quaternions_by_identity: dict[str, list[np.ndarray]] = {}
    with tarfile.open(archive_path, "r:") as archive:
        validate_archive_members(archive)
        for frame_index in range(SOURCE_FRAME_COUNT):
            image_member = archive.extractfile(
                f"{frame_index:06d}.image_{RGB_STREAM}.jpg"
            )
            if image_member is None:
                raise ClipExcluded("missing_rgb_image", f"frame {frame_index}")
            image = cv2.imdecode(
                np.frombuffer(image_member.read(), dtype=np.uint8), cv2.IMREAD_COLOR
            )
            if image is None or image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                raise ClipExcluded("invalid_rgb_image", f"frame {frame_index}")
            info = _read_json(archive, f"{frame_index:06d}.info.json")
            cameras = _read_json(archive, f"{frame_index:06d}.cameras.json")
            objects = _read_json(archive, f"{frame_index:06d}.objects.json")
            if info["device"] != "Aria" or info["participant_id"] != candidate.participant_id:
                raise ClipExcluded("source_identity_mismatch", f"frame {frame_index}")
            if info["sequence_id"] != candidate.sequence_id:
                raise ClipExcluded("source_sequence_mismatch", f"frame {frame_index}")
            timestamp = int(info["image_timestamps_ns"][RGB_STREAM])
            timestamps.append(timestamp)
            camera = cameras.get(RGB_STREAM)
            if camera is None:
                raise ClipExcluded("missing_rgb_camera", f"frame {frame_index}")
            calibration = camera.get("calibration", {})
            if (
                calibration.get("projection_model_type") != "CameraModelType.FISHEYE624"
                or calibration.get("stream_id") != RGB_STREAM
                or calibration.get("image_width") != IMAGE_WIDTH
                or calibration.get("image_height") != IMAGE_HEIGHT
                or len(calibration.get("projection_params", [])) != 15
                or not np.all(
                    np.isfinite(
                        np.asarray(calibration.get("projection_params", []), dtype=np.float64)
                    )
                )
            ):
                raise ClipExcluded("invalid_rgb_calibration", f"frame {frame_index}")
            _validate_transform(camera.get("T_world_from_camera"), "camera", frame_index)
            if not isinstance(objects, dict):
                raise ClipExcluded("invalid_object_annotation", f"frame {frame_index}")
            identities: list[str] = []
            for bop_id_text, instances in objects.items():
                bop_id = int(bop_id_text)
                if not isinstance(instances, list):
                    raise ClipExcluded(
                        "invalid_object_annotation", f"frame {frame_index} bop_id={bop_id}"
                    )
                bop_ids.add(bop_id)
                for instance in instances:
                    try:
                        instance_bop_id = int(instance["object_bop_id"])
                    except (KeyError, TypeError, ValueError):
                        instance_bop_id = -1
                    if not isinstance(instance, dict) or instance_bop_id != bop_id:
                        raise ClipExcluded(
                            "invalid_object_annotation", f"frame {frame_index} bop_id={bop_id}"
                        )
                    uid_value = instance.get("object_uid")
                    if not isinstance(uid_value, str) or not uid_value:
                        raise ClipExcluded(
                            "invalid_object_annotation", f"frame {frame_index} bop_id={bop_id}"
                        )
                    uid = uid_value
                    identity = f"{bop_id}:{uid}"
                    identities.append(identity)
                    for field in ("T_world_from_object", "masks_amodal", "masks_modal"):
                        if field not in instance:
                            raise ClipExcluded(
                                "missing_object_annotation",
                                f"frame={frame_index} object={identity} field={field}",
                            )
                    _validate_transform(
                        instance["T_world_from_object"], identity, frame_index
                    )
                    transform = instance["T_world_from_object"]
                    translations_by_identity.setdefault(identity, []).append(
                        np.asarray(transform["translation_xyz"], dtype=np.float64)
                    )
                    quaternions_by_identity.setdefault(identity, []).append(
                        np.asarray(transform["quaternion_wxyz"], dtype=np.float64)
                    )
                    mask_facts: dict[str, tuple[int, list[int]]] = {}
                    for field in ("masks_amodal", "masks_modal"):
                        mask = instance[field].get(RGB_STREAM)
                        if mask is None:
                            raise ClipExcluded(
                                "missing_rgb_mask",
                                f"frame={frame_index} object={identity} field={field}",
                            )
                        if mask.get("width") != IMAGE_WIDTH or mask.get("height") != IMAGE_HEIGHT:
                            raise ClipExcluded(
                                "invalid_rgb_mask_shape", f"frame={frame_index} object={identity}"
                            )
                        _, _, runs = validate_sparse_rle(mask)
                        area = sum(runs[1::2])
                        mask_facts[field] = (area, runs)
                    amodal_area, amodal_runs = mask_facts["masks_amodal"]
                    modal_area, modal_runs = mask_facts["masks_modal"]
                    if not _runs_are_subset(modal_runs, amodal_runs):
                        raise ClipExcluded(
                            "modal_mask_outside_amodal",
                            f"frame={frame_index} object={identity}",
                        )
                    modal_areas.append(modal_area)
                    amodal_areas.append(amodal_area)
                    if amodal_area:
                        modal_ratios.append(modal_area / amodal_area)
                        if _runs_touch_boundary(amodal_runs, IMAGE_WIDTH, IMAGE_HEIGHT, 16):
                            boundary_observations += 1
                    visibility_by_identity.setdefault(identity, []).append(modal_area > 0)
            if len(identities) != len(set(identities)):
                raise ClipExcluded("duplicate_object_identity", f"frame {frame_index}")
            object_sets.append(tuple(sorted(identities)))
    if not object_sets[0]:
        raise ClipExcluded("empty_object_ledger", str(candidate.clip_id))
    if not modal_ratios:
        raise ClipExcluded("empty_amodal_masks", str(candidate.clip_id))
    if len(set(object_sets)) != 1:
        raise ClipExcluded("unstable_object_ledger", "object identity set changes by frame")
    if tuple(timestamps) != candidate.rgb_timestamps_ns:
        raise ClipExcluded("timestamp_definition_mismatch", str(candidate.clip_id))
    if any(right <= left for left, right in pairwise(timestamps)):
        raise ClipExcluded("non_monotonic_rgb_timestamps", str(candidate.clip_id))
    reappearing_identities = 0
    max_internal_modal_gap = 0
    for visible in visibility_by_identity.values():
        true_indices = [index for index, state in enumerate(visible) if state]
        gaps = [right - left - 1 for left, right in pairwise(true_indices)]
        internal_gap = max(gaps, default=0)
        if internal_gap > 0:
            reappearing_identities += 1
            max_internal_modal_gap = max(max_internal_modal_gap, internal_gap)
    max_translation = 0.0
    max_rotation_degrees = 0.0
    for identity in object_sets[0]:
        translations = translations_by_identity[identity]
        origin = translations[0]
        max_translation = max(
            max_translation,
            max(float(np.linalg.norm(translation - origin)) for translation in translations),
        )
        first_quaternion = quaternions_by_identity[identity][0]
        first_quaternion = first_quaternion / np.linalg.norm(first_quaternion)
        for quaternion in quaternions_by_identity[identity]:
            normalized = quaternion / np.linalg.norm(quaternion)
            cosine = float(np.clip(abs(np.dot(first_quaternion, normalized)), 0.0, 1.0))
            max_rotation_degrees = max(
                max_rotation_degrees, float(np.degrees(2.0 * np.arccos(cosine)))
            )
    min_modal_ratio = round(min(modal_ratios), 12)
    selection_metrics: dict[str, Any] = {
        "object_instance_count": len(object_sets[0]),
        "min_modal_area_pixels": min(modal_areas),
        "mean_modal_to_amodal_ratio": round(float(np.mean(modal_ratios)), 12),
        "min_modal_to_amodal_ratio": min_modal_ratio,
        "max_occlusion_fraction": round(1.0 - min_modal_ratio, 12),
        "reappearing_identity_count": reappearing_identities,
        "max_internal_modal_gap_frames": max_internal_modal_gap,
        "boundary_observation_count": boundary_observations,
        "max_object_translation_m": round(max_translation, 12),
        "max_object_rotation_degrees": round(max_rotation_degrees, 12),
    }
    return ClipFacts(
        participant_id=candidate.participant_id,
        sequence_id=candidate.sequence_id,
        first_timestamp_ns=timestamps[0],
        last_timestamp_ns=timestamps[-1],
        object_ids=object_sets[0],
        object_bop_ids=tuple(sorted(bop_ids)),
        selection_metrics=selection_metrics,
    )


@dataclass(frozen=True)
class FramePayload:
    index: int
    image_bgr: np.ndarray
    info: dict[str, Any]
    camera: dict[str, Any]
    objects: dict[str, Any]


def iter_output_frames(
    archive_path: str | Path, frame_start: int, frame_stop: int
) -> Iterator[FramePayload]:
    if not 0 <= frame_start < frame_stop <= SOURCE_FRAME_COUNT:
        raise ValueError("output frame window is outside the frozen source clip")
    with tarfile.open(archive_path, "r:") as archive:
        for frame_index in range(frame_start, frame_stop):
            image_member = archive.extractfile(f"{frame_index:06d}.image_{RGB_STREAM}.jpg")
            if image_member is None:
                raise ClipExcluded("missing_rgb_image", str(frame_index))
            image = cv2.imdecode(np.frombuffer(image_member.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3):
                raise ClipExcluded("invalid_rgb_image", str(frame_index))
            cameras = _read_json(archive, f"{frame_index:06d}.cameras.json")
            yield FramePayload(
                index=frame_index,
                image_bgr=image,
                info=_read_json(archive, f"{frame_index:06d}.info.json"),
                camera=cameras[RGB_STREAM],
                objects=_read_json(archive, f"{frame_index:06d}.objects.json"),
            )


def _validate_transform(transform: Any, label: str, frame_index: int) -> None:
    if not isinstance(transform, dict):
        raise ClipExcluded("invalid_pose", f"frame={frame_index} object={label}")
    try:
        quaternion = np.asarray(transform["quaternion_wxyz"], dtype=np.float64)
        translation = np.asarray(transform["translation_xyz"], dtype=np.float64)
    except (KeyError, TypeError, ValueError) as error:
        raise ClipExcluded(
            "invalid_pose", f"frame={frame_index} object={label}"
        ) from error
    if (
        quaternion.shape != (4,)
        or translation.shape != (3,)
        or not np.all(np.isfinite(quaternion))
        or not np.all(np.isfinite(translation))
        or float(np.dot(quaternion, quaternion)) <= 0
    ):
        raise ClipExcluded("invalid_pose", f"frame={frame_index} object={label}")


def validate_sparse_rle(mask: dict[str, Any]) -> tuple[int, int, list[int]]:
    if not isinstance(mask, dict):
        raise ClipExcluded("invalid_mask_rle", "mask is not an object")
    width = mask.get("width")
    height = mask.get("height")
    counts = mask.get("rle")
    if (
        not isinstance(width, int)
        or isinstance(width, bool)
        or width <= 0
        or not isinstance(height, int)
        or isinstance(height, bool)
        or height <= 0
        or not isinstance(counts, list)
    ):
        raise ClipExcluded("invalid_mask_rle", "invalid width, height, or count list")
    if len(counts) % 2:
        raise ClipExcluded("invalid_mask_rle", "odd start/length count")
    previous_end = 0
    for start, length in zip(counts[0::2], counts[1::2]):
        if (
            not isinstance(start, int)
            or isinstance(start, bool)
            or not isinstance(length, int)
            or isinstance(length, bool)
            or start < previous_end
            or length <= 0
            or start + length > width * height
        ):
            raise ClipExcluded("invalid_mask_rle", f"run={start},{length}")
        previous_end = start + length
    return width, height, counts


def _runs_are_subset(subset: list[int], superset: list[int]) -> bool:
    superset_index = 0
    for start, length in zip(subset[0::2], subset[1::2]):
        end = start + length
        while (
            superset_index < len(superset)
            and superset[superset_index] + superset[superset_index + 1] <= start
        ):
            superset_index += 2
        if (
            superset_index >= len(superset)
            or start < superset[superset_index]
            or end > superset[superset_index] + superset[superset_index + 1]
        ):
            return False
    return True


def _runs_touch_boundary(
    runs: list[int], width: int, height: int, margin: int
) -> bool:
    for start, length in zip(runs[0::2], runs[1::2]):
        end = start + length - 1
        start_y, start_x = divmod(start, width)
        end_y, end_x = divmod(end, width)
        if (
            start_y < margin
            or end_y >= height - margin
            or start_y != end_y
            or start_x < margin
            or end_x >= width - margin
        ):
            return True
    return False


def decode_sparse_rle(mask: dict[str, Any]) -> np.ndarray:
    width, height, counts = validate_sparse_rle(mask)
    flat = np.zeros(width * height, dtype=np.uint8)
    for start, length in zip(counts[0::2], counts[1::2]):
        flat[start : start + length] = 1
    return flat.reshape((height, width))


@dataclass(frozen=True)
class Mesh:
    vertices: np.ndarray
    edges: np.ndarray
    sha256: str


_COMPONENT_DTYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4", 5126: "<f4"}
_TYPE_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def _accessor_array(document: dict[str, Any], binary: bytes, index: int) -> np.ndarray:
    accessor = document["accessors"][index]
    view = document["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_COMPONENT_DTYPES[accessor["componentType"]])
    width = _TYPE_WIDTHS[accessor["type"]]
    stride = int(view.get("byteStride", dtype.itemsize * width))
    offset = int(view.get("byteOffset", 0)) + int(accessor.get("byteOffset", 0))
    count = int(accessor["count"])
    if count <= 0 or offset < 0 or stride < dtype.itemsize * width:
        raise ValueError("invalid GLB accessor bounds")
    required = offset + (count - 1) * stride + dtype.itemsize * width
    if required > len(binary):
        raise ValueError("GLB accessor exceeds binary chunk")
    if stride == dtype.itemsize * width:
        return np.frombuffer(binary, dtype=dtype, count=count * width, offset=offset).reshape(
            count, width
        )
    result = np.empty((count, width), dtype=dtype)
    for row in range(count):
        result[row] = np.frombuffer(
            binary, dtype=dtype, count=width, offset=offset + row * stride
        )
    return result


def load_glb_mesh(path: str | Path) -> Mesh:
    model_path = Path(path)
    payload = model_path.read_bytes()
    if len(payload) < 20:
        raise ValueError(f"truncated GLB: {model_path}")
    magic, version, declared_length = struct.unpack_from("<III", payload, 0)
    if magic != 0x46546C67 or version != 2 or declared_length != len(payload):
        raise ValueError(f"invalid GLB header: {model_path}")
    chunks: dict[int, bytes] = {}
    offset = 12
    while offset < len(payload):
        if offset + 8 > len(payload):
            raise ValueError(f"truncated GLB chunk header: {model_path}")
        length, chunk_type = struct.unpack_from("<II", payload, offset)
        offset += 8
        if length % 4 or offset + length > len(payload) or chunk_type in chunks:
            raise ValueError(f"invalid GLB chunk layout: {model_path}")
        chunks[chunk_type] = payload[offset : offset + length]
        offset += length
    if offset != len(payload) or 0x4E4F534A not in chunks or 0x004E4942 not in chunks:
        raise ValueError(f"incomplete GLB chunks: {model_path}")
    document = json.loads(chunks[0x4E4F534A])
    binary = chunks[0x004E4942]
    for node in document.get("nodes", []):
        if any(key in node for key in ("matrix", "translation", "rotation", "scale")):
            raise ValueError(f"unsupported transformed GLB node: {model_path}")
    primitives = document["meshes"][0]["primitives"]
    if len(primitives) != 1:
        raise ValueError(f"unexpected GLB primitive layout: {model_path}")
    primitive = primitives[0]
    if primitive.get("mode", 4) != 4:
        raise ValueError(f"GLB primitive is not triangles: {model_path}")
    position_index = primitive.get("attributes", {}).get("POSITION")
    if position_index is None or "indices" not in primitive:
        raise ValueError(f"GLB has no indexed POSITION primitive: {model_path}")
    vertices = _accessor_array(document, binary, position_index).astype(np.float64)
    indices = _accessor_array(document, binary, primitive["indices"]).reshape(-1)
    if (
        vertices.ndim != 2
        or vertices.shape[1] != 3
        or not np.all(np.isfinite(vertices))
        or len(indices) % 3
        or int(np.max(indices)) >= len(vertices)
    ):
        raise ValueError(f"GLB indices are not triangles: {model_path}")
    triangles = indices.reshape(-1, 3)
    edge_set = {
        tuple(sorted((int(left), int(right))))
        for triangle in triangles
        for left, right in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0]))
        if left != right
    }
    edges = np.asarray(sorted(edge_set), dtype=np.int64)
    if len(edges) > MAX_MESH_EDGES:
        positions = np.linspace(0, len(edges) - 1, MAX_MESH_EDGES, dtype=np.int64)
        edges = edges[positions]
    return Mesh(
        vertices=vertices,
        edges=edges,
        sha256=hashlib.sha256(payload).hexdigest(),
    )


def load_models(model_root: str | Path, bop_ids: tuple[int, ...]) -> dict[int, Mesh]:
    root = Path(model_root)
    return {
        bop_id: load_glb_mesh(root / f"obj_{bop_id:06d}.glb") for bop_id in bop_ids
    }
