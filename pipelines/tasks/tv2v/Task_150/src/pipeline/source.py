from __future__ import annotations

import io
import math
import re
import zipfile
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO, Literal, Self
from urllib.parse import urlparse

ANNOTATION_FILES = (
    "groundtruth.txt",
    "full_occlusion.txt",
    "out_of_view.txt",
    "nlp.txt",
)
FRAME_SUFFIXES = {".jpg", ".jpeg", ".png"}
S3_READ_CHUNK_BYTES = 1024 * 1024
S3_ANNOTATION_WORKERS = 12


class S3RangeReader(io.RawIOBase):
    """Seekable, bounded-memory reader for one immutable S3 object."""

    def __init__(
        self,
        client: Any,
        *,
        bucket: str,
        key: str,
        size: int,
        version_id: str | None = None,
        chunk_bytes: int = S3_READ_CHUNK_BYTES,
    ):
        if size < 0:
            raise ValueError("S3 object size cannot be negative")
        if chunk_bytes <= 0:
            raise ValueError("S3 read chunk size must be positive")
        self.client = client
        self.bucket = bucket
        self.key = key
        self.size = size
        self.version_id = version_id
        self.chunk_bytes = chunk_bytes
        self.position = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._max_cached_chunks = 4

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"Invalid seek whence: {whence}")
        if position < 0:
            raise ValueError("Negative seek position")
        self.position = position
        return self.position

    def _load_cache(self, position: int) -> None:
        start = (position // self.chunk_bytes) * self.chunk_bytes
        end = min(self.size, start + self.chunk_bytes) - 1
        if end < start:
            self._cache[start] = b""
            return
        arguments: dict[str, Any] = {
            "Bucket": self.bucket,
            "Key": self.key,
            "Range": f"bytes={start}-{end}",
        }
        if self.version_id is not None:
            arguments["VersionId"] = self.version_id
        response = self.client.get_object(**arguments)
        payload = response["Body"].read()
        expected = end - start + 1
        if len(payload) != expected:
            raise OSError(
                f"Short S3 range read for s3://{self.bucket}/{self.key}: "
                f"{len(payload)} != {expected}"
            )
        self._cache[start] = payload
        self._cache.move_to_end(start)
        while len(self._cache) > self._max_cached_chunks:
            self._cache.popitem(last=False)

    def read(self, size: int = -1) -> bytes:
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            remaining = self.size - self.position
        else:
            remaining = min(size, self.size - self.position)
        chunks: list[bytes] = []
        while remaining:
            cache_start = (self.position // self.chunk_bytes) * self.chunk_bytes
            if cache_start not in self._cache:
                self._load_cache(self.position)
            payload = self._cache[cache_start]
            self._cache.move_to_end(cache_start)
            cache_end = cache_start + len(payload)
            offset = self.position - cache_start
            count = min(remaining, cache_end - self.position)
            if count <= 0:
                raise OSError(f"Could not advance S3 range reader for {self.key}")
            chunks.append(payload[offset : offset + count])
            self.position += count
            remaining -= count
        return b"".join(chunks)


@dataclass(frozen=True)
class BoundingBox:
    x: float
    y: float
    width: float
    height: float


@dataclass(frozen=True)
class SequenceLocation:
    category: str
    sequence_id: str
    split: str
    kind: Literal["zip", "directory", "s3_zip"]
    container: Path
    prefix: str
    frame_names: tuple[str, ...]
    container_bytes: int | None = None
    s3_bucket: str | None = None
    s3_key: str | None = None
    s3_version_id: str | None = None

    @property
    def frame_count(self) -> int:
        return len(self.frame_names)


@dataclass(frozen=True)
class SequenceAnnotations:
    location: SequenceLocation
    description: str
    boxes: tuple[BoundingBox, ...]
    full_occlusion: tuple[int, ...]
    out_of_view: tuple[int, ...]

    @property
    def frame_count(self) -> int:
        return self.location.frame_count


class LaSOTSource:
    """Read LaSOT from local ZIPs/directories or per-category ZIPs in S3."""

    def __init__(
        self,
        raw_root: Path | None = None,
        raw_s3_prefix: str | None = None,
        aws_profile: str | None = None,
        s3_client: Any | None = None,
    ):
        if (raw_root is None) == (raw_s3_prefix is None):
            raise ValueError("Exactly one of raw_root or raw_s3_prefix is required")
        self.raw_root = Path(raw_root) if raw_root is not None else None
        self.raw_s3_prefix = (
            raw_s3_prefix.rstrip("/") if raw_s3_prefix is not None else None
        )
        self.s3_bucket: str | None = None
        self.s3_key_prefix: str | None = None
        self.s3_client: Any | None = None
        if self.raw_s3_prefix is not None:
            parsed = urlparse(self.raw_s3_prefix)
            if parsed.scheme != "s3" or not parsed.netloc:
                raise ValueError(f"Invalid S3 Raw prefix: {self.raw_s3_prefix}")
            self.s3_bucket = parsed.netloc
            self.s3_key_prefix = parsed.path.lstrip("/").rstrip("/")
            if not self.s3_key_prefix:
                raise ValueError("S3 Raw prefix must include a key prefix")
            if s3_client is not None:
                self.s3_client = s3_client
            else:
                import boto3
                from botocore.config import Config

                self.s3_client = boto3.Session(profile_name=aws_profile).client(
                    "s3",
                    config=Config(max_pool_connections=32),
                )
        self._archive_identifier: tuple[str, str] | None = None
        self._archive_handle: zipfile.ZipFile | None = None
        self._archive_stream: S3RangeReader | None = None
        self._split_by_sequence = self._load_split_map()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        if self._archive_handle is not None:
            self._archive_handle.close()
        if self._archive_stream is not None:
            self._archive_stream.close()
        self._archive_identifier = None
        self._archive_handle = None
        self._archive_stream = None

    def _s3_key(self, filename: str) -> str:
        if self.s3_key_prefix is None:
            raise RuntimeError("S3 source is not configured")
        return f"{self.s3_key_prefix}/{filename}"

    def _s3_read_bytes(self, filename: str) -> bytes:
        if self.s3_client is None or self.s3_bucket is None:
            raise RuntimeError("S3 source is not configured")
        key = self._s3_key(filename)
        head = self.s3_client.head_object(Bucket=self.s3_bucket, Key=key)
        arguments: dict[str, Any] = {"Bucket": self.s3_bucket, "Key": key}
        if head.get("VersionId") is not None:
            arguments["VersionId"] = head["VersionId"]
        response = self.s3_client.get_object(**arguments)
        return response["Body"].read()

    def _load_split_map(self) -> dict[str, str]:
        result: dict[str, str] = {}
        for filename, split in (
            ("training_set.txt", "train"),
            ("testing_set.txt", "test"),
        ):
            if self.raw_root is not None:
                path = self.raw_root / filename
                if not path.is_file():
                    continue
                payload = path.read_bytes()
            else:
                payload = self._s3_read_bytes(filename)
            for line in payload.decode("utf-8-sig").splitlines():
                sequence_id = line.strip()
                if not sequence_id:
                    continue
                previous = result.setdefault(sequence_id, split)
                if previous != split:
                    raise ValueError(
                        f"Sequence appears in both LaSOT splits: {sequence_id}"
                    )
        return result

    def _archive(self, location: SequenceLocation) -> zipfile.ZipFile:
        identifier = (location.kind, str(location.container))
        if self._archive_identifier != identifier or self._archive_handle is None:
            self.close()
            self._archive_identifier = identifier
            if location.kind == "s3_zip":
                if (
                    self.s3_client is None
                    or location.s3_bucket is None
                    or location.s3_key is None
                    or location.container_bytes is None
                ):
                    raise RuntimeError("Incomplete S3 ZIP location")
                self._archive_stream = S3RangeReader(
                    self.s3_client,
                    bucket=location.s3_bucket,
                    key=location.s3_key,
                    size=location.container_bytes,
                    version_id=location.s3_version_id,
                )
                self._archive_handle = zipfile.ZipFile(self._archive_stream)
            else:
                self._archive_handle = zipfile.ZipFile(location.container)
        return self._archive_handle

    @staticmethod
    def _sequence_category(sequence_id: str) -> str:
        category, separator, suffix = sequence_id.rpartition("-")
        if not separator or not category or not suffix.isdigit():
            raise ValueError(f"Invalid LaSOT sequence ID: {sequence_id}")
        return category

    @staticmethod
    def _sort_frame_names(names: list[str], *, sequence_id: str) -> tuple[str, ...]:
        if not names:
            raise ValueError(f"No frames found for {sequence_id}")
        indexed: list[tuple[int, str]] = []
        for name in names:
            stem = Path(name).stem
            if not stem.isdigit():
                raise ValueError(f"Non-numeric frame name in {sequence_id}: {name}")
            indexed.append((int(stem), name))
        indexed.sort()
        numbers = [number for number, _ in indexed]
        expected = list(range(1, len(indexed) + 1))
        if numbers != expected:
            raise ValueError(f"Non-contiguous frame numbering in {sequence_id}")
        return tuple(name for _, name in indexed)

    def _split(self, sequence_id: str) -> str:
        split = self._split_by_sequence.get(sequence_id)
        if split is None:
            raise ValueError(
                "Sequence is absent from training_set.txt/testing_set.txt: "
                f"{sequence_id}"
            )
        return split

    def _locations_from_zip_names(
        self,
        path: Path,
        names: list[str],
        *,
        kind: Literal["zip", "s3_zip"] = "zip",
        container_bytes: int | None = None,
        s3_key: str | None = None,
        s3_version_id: str | None = None,
    ) -> list[SequenceLocation]:
        prefixes = sorted(
            {
                name.split("/", 1)[0]
                for name in names
                if "/" in name and name.endswith("/groundtruth.txt")
            },
            key=lambda value: (
                self._sequence_category(value).casefold(),
                int(value.rsplit("-", 1)[1]),
            ),
        )
        results: list[SequenceLocation] = []
        name_set = set(names)
        for sequence_id in prefixes:
            for annotation in ANNOTATION_FILES:
                member = f"{sequence_id}/{annotation}"
                if member not in name_set:
                    raise ValueError(f"Missing {member} in {path.name}")
            frame_names = [
                name.rsplit("/", 1)[1]
                for name in names
                if name.startswith(f"{sequence_id}/img/")
                and Path(name).suffix.casefold() in FRAME_SUFFIXES
            ]
            category = self._sequence_category(sequence_id)
            if category.casefold() != path.stem.casefold():
                raise ValueError(
                    f"ZIP/category mismatch: {path.name} contains {sequence_id}"
                )
            results.append(
                SequenceLocation(
                    category=category,
                    sequence_id=sequence_id,
                    split=self._split(sequence_id),
                    kind=kind,
                    container=path,
                    prefix=sequence_id,
                    frame_names=self._sort_frame_names(
                        frame_names, sequence_id=sequence_id
                    ),
                    container_bytes=(
                        container_bytes
                        if container_bytes is not None
                        else path.stat().st_size
                    ),
                    s3_bucket=self.s3_bucket if kind == "s3_zip" else None,
                    s3_key=s3_key,
                    s3_version_id=s3_version_id,
                )
            )
        return results

    def _discover_zip(self, path: Path) -> list[SequenceLocation]:
        with zipfile.ZipFile(path) as archive:
            names = [
                item.filename for item in archive.infolist() if not item.is_dir()
            ]
        return self._locations_from_zip_names(path, names)

    def _discover_s3_object(
        self,
        item: dict[str, Any],
    ) -> list[SequenceLocation]:
        if self.s3_client is None or self.s3_bucket is None:
            raise RuntimeError("S3 source is not configured")
        key = item["Key"]
        filename = key.rsplit("/", 1)[-1]
        head = self.s3_client.head_object(Bucket=self.s3_bucket, Key=key)
        size = int(head["ContentLength"])
        reader = S3RangeReader(
            self.s3_client,
            bucket=self.s3_bucket,
            key=key,
            size=size,
            version_id=head.get("VersionId"),
        )
        with reader, zipfile.ZipFile(reader) as archive:
            names = [
                member.filename
                for member in archive.infolist()
                if not member.is_dir()
            ]
        return self._locations_from_zip_names(
            Path(filename),
            names,
            kind="s3_zip",
            container_bytes=size,
            s3_key=key,
            s3_version_id=head.get("VersionId"),
        )

    def _discover_s3_zips(self) -> list[SequenceLocation]:
        if (
            self.s3_client is None
            or self.s3_bucket is None
            or self.s3_key_prefix is None
        ):
            return []
        prefix = f"{self.s3_key_prefix}/"
        objects: list[dict[str, Any]] = []
        paginator = self.s3_client.get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.s3_bucket, Prefix=prefix):
            for item in page.get("Contents", []):
                relative = item["Key"][len(prefix) :]
                if "/" not in relative and relative.casefold().endswith(".zip"):
                    objects.append(item)
        ordered = sorted(objects, key=lambda value: value["Key"].casefold())
        results: list[SequenceLocation] = []
        if not ordered:
            return results
        workers = min(S3_ANNOTATION_WORKERS, len(ordered))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            for discovered in executor.map(self._discover_s3_object, ordered):
                results.extend(discovered)
        return results

    @staticmethod
    def _looks_like_sequence(path: Path) -> bool:
        return (
            path.is_dir()
            and (path / "img").is_dir()
            and all((path / filename).is_file() for filename in ANNOTATION_FILES)
        )

    def _discover_directories(self) -> list[SequenceLocation]:
        if self.raw_root is None:
            return []
        candidates: list[Path] = []
        for child in sorted(
            self.raw_root.iterdir(), key=lambda item: item.name.casefold()
        ):
            if not child.is_dir():
                continue
            if self._looks_like_sequence(child):
                candidates.append(child)
                continue
            candidates.extend(
                nested
                for nested in sorted(
                    child.iterdir(), key=lambda item: item.name.casefold()
                )
                if self._looks_like_sequence(nested)
            )
        results: list[SequenceLocation] = []
        for directory in candidates:
            sequence_id = directory.name
            category = self._sequence_category(sequence_id)
            frame_names = [
                path.name
                for path in (directory / "img").iterdir()
                if path.is_file() and path.suffix.casefold() in FRAME_SUFFIXES
            ]
            results.append(
                SequenceLocation(
                    category=category,
                    sequence_id=sequence_id,
                    split=self._split(sequence_id),
                    kind="directory",
                    container=directory,
                    prefix="",
                    frame_names=self._sort_frame_names(
                        frame_names, sequence_id=sequence_id
                    ),
                )
            )
        return results

    def discover(self) -> tuple[SequenceLocation, ...]:
        if not self._split_by_sequence:
            raise ValueError(
                "LaSOT Raw root must contain training_set.txt and testing_set.txt"
            )
        locations: dict[str, SequenceLocation] = {}
        zip_locations: list[SequenceLocation] = []
        if self.raw_root is not None:
            for path in sorted(
                self.raw_root.glob("*.zip"), key=lambda item: item.name.casefold()
            ):
                zip_locations.extend(self._discover_zip(path))
        else:
            zip_locations.extend(self._discover_s3_zips())
        for location in zip_locations:
            if location.sequence_id in locations:
                raise ValueError(
                    f"Duplicate sequence source: {location.sequence_id}"
                )
            locations[location.sequence_id] = location
        for location in self._discover_directories():
            if location.sequence_id in locations:
                raise ValueError(
                    "Sequence is present in both ZIP and extracted form: "
                    f"{location.sequence_id}"
                )
            locations[location.sequence_id] = location
        return tuple(
            sorted(
                locations.values(),
                key=lambda item: (
                    0 if item.split == "train" else 1,
                    item.category.casefold(),
                    int(item.sequence_id.rsplit("-", 1)[1]),
                ),
            )
        )

    def _read_bytes(self, location: SequenceLocation, relative: str) -> bytes:
        if location.kind in {"zip", "s3_zip"}:
            member = f"{location.prefix}/{relative}"
            return self._archive(location).read(member)
        return (location.container / relative).read_bytes()

    def open_frame(self, location: SequenceLocation, frame_name: str) -> BinaryIO:
        if location.kind in {"zip", "s3_zip"}:
            member = f"{location.prefix}/img/{frame_name}"
            return self._archive(location).open(member)
        return (location.container / "img" / frame_name).open("rb")

    @staticmethod
    def _parse_boxes(payload: str, *, sequence_id: str) -> tuple[BoundingBox, ...]:
        boxes: list[BoundingBox] = []
        for line_number, line in enumerate(payload.splitlines(), start=1):
            if not line.strip():
                continue
            fields = [value for value in re.split(r"[\s,]+", line.strip()) if value]
            if len(fields) != 4:
                raise ValueError(
                    f"{sequence_id} groundtruth line {line_number} has "
                    f"{len(fields)} fields"
                )
            values = tuple(float(value) for value in fields)
            if not all(math.isfinite(value) for value in values):
                raise ValueError(
                    f"{sequence_id} groundtruth line {line_number} is non-finite"
                )
            boxes.append(BoundingBox(*values))
        return tuple(boxes)

    @staticmethod
    def _parse_flags(payload: str, *, sequence_id: str, field: str) -> tuple[int, ...]:
        values = tuple(int(value) for value in re.findall(r"-?\d+", payload))
        if any(value not in {0, 1} for value in values):
            raise ValueError(f"{sequence_id} {field} must contain only 0/1")
        return values

    def _load_annotations_with(
        self,
        location: SequenceLocation,
        read_bytes: Callable[[str], bytes],
    ) -> SequenceAnnotations:
        sequence_id = location.sequence_id
        boxes = self._parse_boxes(
            read_bytes("groundtruth.txt").decode("utf-8-sig"),
            sequence_id=sequence_id,
        )
        full_occlusion = self._parse_flags(
            read_bytes("full_occlusion.txt").decode("utf-8-sig"),
            sequence_id=sequence_id,
            field="full_occlusion",
        )
        out_of_view = self._parse_flags(
            read_bytes("out_of_view.txt").decode("utf-8-sig"),
            sequence_id=sequence_id,
            field="out_of_view",
        )
        description = read_bytes("nlp.txt").decode("utf-8-sig").strip()
        lengths = {
            "frames": location.frame_count,
            "groundtruth": len(boxes),
            "full_occlusion": len(full_occlusion),
            "out_of_view": len(out_of_view),
        }
        if len(set(lengths.values())) != 1:
            raise ValueError(
                f"Annotation/frame length mismatch for {sequence_id}: {lengths}"
            )
        return SequenceAnnotations(
            location=location,
            description=description,
            boxes=boxes,
            full_occlusion=full_occlusion,
            out_of_view=out_of_view,
        )

    def load_annotations(self, location: SequenceLocation) -> SequenceAnnotations:
        return self._load_annotations_with(
            location,
            lambda relative: self._read_bytes(location, relative),
        )

    def _load_s3_annotation_group(
        self,
        locations: tuple[SequenceLocation, ...],
    ) -> dict[str, SequenceAnnotations | Exception]:
        first = locations[0]
        if (
            self.s3_client is None
            or first.s3_bucket is None
            or first.s3_key is None
            or first.container_bytes is None
        ):
            raise RuntimeError("Incomplete S3 annotation group")
        results: dict[str, SequenceAnnotations | Exception] = {}
        reader = S3RangeReader(
            self.s3_client,
            bucket=first.s3_bucket,
            key=first.s3_key,
            size=first.container_bytes,
            version_id=first.s3_version_id,
        )
        with reader, zipfile.ZipFile(reader) as archive:
            for location in locations:
                try:
                    results[location.sequence_id] = self._load_annotations_with(
                        location,
                        lambda relative, item=location: archive.read(
                            f"{item.prefix}/{relative}"
                        ),
                    )
                except (OSError, UnicodeError, ValueError) as error:
                    results[location.sequence_id] = error
        return results

    def load_annotations_many(
        self,
        locations: tuple[SequenceLocation, ...],
    ) -> dict[str, SequenceAnnotations | Exception]:
        if not locations:
            return {}
        if any(location.kind != "s3_zip" for location in locations):
            results: dict[str, SequenceAnnotations | Exception] = {}
            for location in locations:
                try:
                    results[location.sequence_id] = self.load_annotations(location)
                except (OSError, UnicodeError, ValueError) as error:
                    results[location.sequence_id] = error
            return results
        grouped: dict[tuple[str, str | None], list[SequenceLocation]] = {}
        for location in locations:
            if location.s3_key is None:
                raise RuntimeError("S3 ZIP location has no object key")
            grouped.setdefault(
                (location.s3_key, location.s3_version_id),
                [],
            ).append(location)
        results = {}
        workers = min(S3_ANNOTATION_WORKERS, len(grouped))
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = [
                executor.submit(
                    self._load_s3_annotation_group,
                    tuple(group),
                )
                for group in grouped.values()
            ]
            for future in as_completed(futures):
                results.update(future.result())
        return results
