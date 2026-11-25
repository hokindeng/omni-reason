"""Bounded local and sequential S3-tar readers for MM-AU source frames."""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from .annotations import Candidate
from .config import (
    ARCHIVE_GROUPS,
    CAP_ANNOTATION_KEY,
    DADA_ANNOTATION_KEY,
    RAW_BUCKET,
)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
PART_RE = re.compile(r"\.part_[a-z]+$")


def digest_frames(frames: Sequence[bytes]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(len(frame).to_bytes(8, "big"))
        digest.update(frame)
    return digest.hexdigest()


@dataclass(frozen=True)
class FramePayload:
    candidate: Candidate
    target_frames: tuple[bytes, ...]
    input_frames: tuple[bytes, ...]
    target_source_sha256: str
    input_source_sha256: str
    actual_total_frames: int
    first_frame_name: str
    last_frame_name: str


class ConcatenatedS3Reader(io.RawIOBase):
    """Expose lexically ordered S3 split parts as one forward-only byte stream."""

    def __init__(self, client: Any, bucket: str, keys: Sequence[str]) -> None:
        super().__init__()
        if not keys:
            raise ValueError("at least one S3 part is required")
        self._client = client
        self._bucket = bucket
        self._keys = tuple(keys)
        self._part_index = 0
        self._body: Any | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def _open_next(self) -> bool:
        if self._body is not None:
            self._body.close()
            self._body = None
        if self._part_index >= len(self._keys):
            return False
        key = self._keys[self._part_index]
        self._part_index += 1
        self._body = self._client.get_object(Bucket=self._bucket, Key=key)["Body"]
        return True

    def readinto(self, buffer: bytearray | memoryview) -> int:
        view = memoryview(buffer)
        total = 0
        while total < len(view):
            if self._body is None and not self._open_next():
                break
            block = self._body.read(len(view) - total)
            if not block:
                self._body.close()
                self._body = None
                continue
            view[total : total + len(block)] = block
            total += len(block)
        return total

    def close(self) -> None:
        if self._body is not None:
            self._body.close()
            self._body = None
        super().close()


def _list_objects(client: Any, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    objects: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=RAW_BUCKET, Prefix=prefix):
        objects.extend(page.get("Contents", []))
    return sorted(objects, key=lambda item: item["Key"])


def group_part_objects(client: Any, group_name: str) -> list[dict[str, Any]]:
    group = ARCHIVE_GROUPS[group_name]
    objects = [
        item
        for item in _list_objects(client, group.raw_prefix)
        if PART_RE.search(str(item["Key"]))
    ]
    if not objects:
        raise ValueError(f"no multipart archive objects found for {group_name}")
    return objects


def source_inventory(client: Any, groups: Sequence[str]) -> list[dict[str, Any]]:
    keys = {CAP_ANNOTATION_KEY, DADA_ANNOTATION_KEY}
    for group_name in groups:
        keys.update(item["Key"] for item in group_part_objects(client, group_name))
    inventory: list[dict[str, Any]] = []
    for key in sorted(keys):
        head = client.head_object(Bucket=RAW_BUCKET, Key=key)
        inventory.append(
            {
                "key": key,
                "size": int(head["ContentLength"]),
                "etag": str(head["ETag"]).strip('"'),
                "version_id": head.get("VersionId"),
                "last_modified": head["LastModified"].isoformat(),
            }
        )
    return inventory


def _member_identity(name: str) -> tuple[int, int, str] | None:
    path = PurePosixPath(name.lstrip("./"))
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        return None
    parts = path.parts
    try:
        image_index = len(parts) - 1 - tuple(reversed(parts)).index("images")
    except ValueError:
        return None
    if image_index < 2 or image_index != len(parts) - 2:
        return None
    try:
        accident_type = int(parts[image_index - 2])
        video_id = int(parts[image_index - 1])
        int(path.stem)
    except ValueError:
        return None
    return accident_type, video_id, path.name


def _payload_from_selected(
    candidate: Candidate,
    frames: list[tuple[str, bytes]],
    actual_total_frames: int,
    first_frame_name: str,
    last_frame_name: str,
) -> FramePayload:
    target_start, target_end = candidate.target_interval
    input_start, input_end = candidate.input_interval
    expected_numbers = list(range(target_start + 1, target_end + 1)) + list(
        range(input_start + 1, input_end + 1)
    )
    observed_numbers = sorted(int(Path(name).stem) for name, _ in frames)
    if observed_numbers != expected_numbers:
        raise ValueError(
            f"{candidate.source_sample_id}: selected frame numbers {observed_numbers} "
            f"!= required {expected_numbers}"
        )
    frames.sort(key=lambda item: int(Path(item[0]).stem))
    target = tuple(value for _, value in frames[: len(expected_numbers) // 2])
    input_frames = tuple(value for _, value in frames[len(expected_numbers) // 2 :])
    return FramePayload(
        candidate=candidate,
        target_frames=target,
        input_frames=input_frames,
        target_source_sha256=digest_frames(target),
        input_source_sha256=digest_frames(input_frames),
        actual_total_frames=actual_total_frames,
        first_frame_name=first_frame_name,
        last_frame_name=last_frame_name,
    )


def iter_s3_group_payloads(
    client: Any,
    group_name: str,
    candidates: Sequence[Candidate],
) -> Iterator[FramePayload]:
    """Yield selected sequences while reading a split tar.gz exactly once."""
    if not candidates:
        return
    requested = {(item.accident_type, item.video_id): item for item in candidates}
    if len(requested) != len(candidates):
        raise ValueError(f"duplicate requested source identity in {group_name}")
    part_keys = [item["Key"] for item in group_part_objects(client, group_name)]
    raw = ConcatenatedS3Reader(client, RAW_BUCKET, part_keys)
    buffered = io.BufferedReader(raw, buffer_size=8 * 1024 * 1024)
    completed: set[tuple[int, int]] = set()
    current_key: tuple[int, int] | None = None
    current_candidate: Candidate | None = None
    current_count = 0
    current_selected: list[tuple[str, bytes]] = []
    current_first = ""
    current_last = ""
    current_frame_numbers: set[int] = set()

    def finalize() -> FramePayload | None:
        nonlocal current_key, current_candidate, current_count
        nonlocal current_selected, current_first, current_last, current_frame_numbers
        payload = None
        if current_candidate is not None:
            payload = _payload_from_selected(
                current_candidate,
                current_selected,
                current_count,
                current_first,
                current_last,
            )
            completed.add(current_key)
        current_key = None
        current_candidate = None
        current_count = 0
        current_selected = []
        current_first = ""
        current_last = ""
        current_frame_numbers = set()
        return payload

    try:
        with tarfile.open(fileobj=buffered, mode="r|gz") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                identity = _member_identity(member.name)
                if identity is None:
                    continue
                accident_type, video_id, frame_name = identity
                key = (accident_type, video_id)
                if key != current_key:
                    payload = finalize()
                    if payload is not None:
                        yield payload
                        if len(completed) == len(requested):
                            return
                    if key in completed:
                        raise ValueError(f"archive sequence is non-contiguous: {group_name}:{key}")
                    current_key = key
                    current_candidate = requested.get(key)
                frame_number = int(Path(frame_name).stem)
                if frame_number in current_frame_numbers:
                    raise ValueError(f"duplicate archive frame: {group_name}:{key}:{frame_name}")
                current_frame_numbers.add(frame_number)
                current_count += 1
                current_first = min(current_first, frame_name) if current_first else frame_name
                current_last = max(current_last, frame_name) if current_last else frame_name
                if current_candidate is None:
                    continue
                zero_based = frame_number - 1
                target_start, target_end = current_candidate.target_interval
                input_start, input_end = current_candidate.input_interval
                if not (
                    target_start <= zero_based < target_end
                    or input_start <= zero_based < input_end
                ):
                    continue
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError(f"unable to read archive member {member.name}")
                current_selected.append((frame_name, extracted.read()))
            payload = finalize()
            if payload is not None:
                yield payload
    finally:
        buffered.close()
    missing = sorted(set(requested) - completed)
    if missing:
        raise ValueError(f"selected source sequences were absent from {group_name}: {missing}")


def _local_sequence_dir(raw_root: Path, candidate: Candidate) -> Path:
    if candidate.dataset == "cap":
        group_component = {
            "cap_1-10": "1-10",
            "cap_11": "11",
            "cap_12-42": "12-42",
            "cap_43": "43",
            "cap_44-62": "44-62",
        }[candidate.archive_group]
        return (
            raw_root
            / "CAP-DATA"
            / group_component
            / str(candidate.accident_type)
            / f"{candidate.video_id:06d}"
            / "images"
        )
    return (
        raw_root
        / "DADA-DATA"
        / str(candidate.accident_type)
        / f"{candidate.video_id:03d}"
        / "images"
    )


def load_local_payload(raw_root: Path, candidate: Candidate) -> FramePayload:
    directory = _local_sequence_dir(raw_root, candidate)
    if not directory.is_dir():
        raise ValueError(f"source sequence directory is missing: {directory}")
    paths = sorted(
        (path for path in directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES),
        key=lambda path: int(path.stem),
    )
    target_start, target_end = candidate.target_interval
    input_start, input_end = candidate.input_interval
    selected = paths[target_start:target_end] + paths[input_start:input_end]
    frames = [(path.name, path.read_bytes()) for path in selected]
    return _payload_from_selected(
        candidate,
        frames,
        len(paths),
        paths[0].name,
        paths[-1].name,
    )
