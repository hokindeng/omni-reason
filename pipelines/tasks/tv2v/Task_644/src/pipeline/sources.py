"""Discover frame-aligned MPI Sintel clean/albedo windows."""
from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import BinaryIO, Callable
from urllib.parse import urlparse

import boto3

from .config import (
    EXPECTED_CANDIDATES,
    EXPECTED_SEQUENCES,
    STRIDE_FRAMES,
    WINDOW_FRAMES,
)

FRAME_RE = re.compile(r"^frame_(\d+)\.png$")


class S3RangeReader(io.RawIOBase):
    """Minimal seekable S3 object reader used by zipfile without a 5.6 GB download."""

    def __init__(self, uri: str):
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
            raise ValueError(f"invalid S3 URI: {uri}")
        self.bucket = parsed.netloc
        self.key = parsed.path.lstrip("/")
        self.client = boto3.client("s3")
        head = self.client.head_object(Bucket=self.bucket, Key=self.key)
        self.length = int(head["ContentLength"])
        self.position = 0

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
            position = self.length + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = min(position, self.length)
        return self.position

    def readinto(self, buffer: bytearray | memoryview) -> int:
        if self.position >= self.length:
            return 0
        requested = min(len(buffer), self.length - self.position)
        end = self.position + requested - 1
        body = self.client.get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={self.position}-{end}",
        )["Body"].read()
        if len(body) != requested:
            raise IOError(f"short S3 range read: expected {requested}, received {len(body)}")
        buffer[:requested] = body
        self.position += requested
        return requested


@dataclass(frozen=True)
class Candidate:
    sequence: str
    start_index: int
    frame_ids: tuple[str, ...]
    read_clean: Callable[[str], bytes]
    read_albedo: Callable[[str], bytes]

    @property
    def source_id(self) -> str:
        return (
            f"clean_to_albedo/{self.sequence}/"
            f"frames_{self.frame_ids[0]}-{self.frame_ids[-1]}"
        )


class SintelSource:
    def __init__(self, dataset_root: str):
        self.dataset_root = dataset_root
        self._handle: BinaryIO | None = None
        self._archive: zipfile.ZipFile | None = None

    def __enter__(self) -> "SintelSource":
        if self.dataset_root.startswith("s3://"):
            self._handle = io.BufferedReader(S3RangeReader(self.dataset_root), buffer_size=1024 * 1024)
            self._archive = zipfile.ZipFile(self._handle)
        else:
            path = Path(self.dataset_root).expanduser().resolve()
            if path.is_file():
                self._archive = zipfile.ZipFile(path)
            elif not path.is_dir():
                raise FileNotFoundError(f"dataset root does not exist: {path}")
        return self

    def __exit__(self, *_: object) -> None:
        if self._archive is not None:
            self._archive.close()
        if self._handle is not None:
            self._handle.close()

    @staticmethod
    def _asset_parts(name: str) -> tuple[str, str, str] | None:
        parts = PurePosixPath(name).parts
        for index, part in enumerate(parts):
            if part == "training" and len(parts) > index + 3:
                category, sequence, filename = parts[index + 1 : index + 4]
                return category, sequence, filename
        return None

    def candidates(self) -> list[Candidate]:
        if self._archive is not None:
            return self._zip_candidates()
        return self._directory_candidates(Path(self.dataset_root).expanduser().resolve())

    def _zip_candidates(self) -> list[Candidate]:
        assert self._archive is not None
        names = self._archive.namelist()
        if len(names) != len(set(names)):
            raise ValueError("archive contains duplicate member names")
        pairs: dict[str, dict[str, dict[str, str]]] = {}
        for name in sorted(names):
            parsed = self._asset_parts(name)
            if parsed is None:
                continue
            category, sequence, filename = parsed
            match = FRAME_RE.fullmatch(filename)
            if category not in {"clean", "albedo"} or match is None:
                continue
            frame_id = match.group(1)
            bucket = pairs.setdefault(sequence, {"clean": {}, "albedo": {}})[category]
            if frame_id in bucket:
                raise ValueError(f"duplicate {category} frame {sequence}/{frame_id}")
            bucket[frame_id] = name
        archive = self._archive
        return _build_candidates(
            pairs,
            lambda sequence, frame_id: archive.read(pairs[sequence]["clean"][frame_id]),
            lambda sequence, frame_id: archive.read(pairs[sequence]["albedo"][frame_id]),
        )

    def _directory_candidates(self, root: Path) -> list[Candidate]:
        pairs: dict[str, dict[str, dict[str, Path]]] = {}
        for path in sorted(root.rglob("frame_*.png")):
            parsed = self._asset_parts(path.relative_to(root).as_posix())
            if parsed is None:
                continue
            category, sequence, filename = parsed
            match = FRAME_RE.fullmatch(filename)
            if category not in {"clean", "albedo"} or match is None:
                continue
            pairs.setdefault(sequence, {"clean": {}, "albedo": {}})[category][match.group(1)] = path
        return _build_candidates(
            pairs,
            lambda sequence, frame_id: pairs[sequence]["clean"][frame_id].read_bytes(),
            lambda sequence, frame_id: pairs[sequence]["albedo"][frame_id].read_bytes(),
        )


def _build_candidates(
    pairs: dict,
    clean_reader: Callable[[str, str], bytes],
    albedo_reader: Callable[[str, str], bytes],
) -> list[Candidate]:
    if len(pairs) != EXPECTED_SEQUENCES:
        raise ValueError(f"expected {EXPECTED_SEQUENCES} paired sequences, found {len(pairs)}")
    result: list[Candidate] = []
    for sequence in sorted(pairs):
        clean_ids = sorted(pairs[sequence]["clean"], key=int)
        albedo_ids = sorted(pairs[sequence]["albedo"], key=int)
        if clean_ids != albedo_ids:
            raise ValueError(f"clean/albedo frame IDs differ for {sequence}")
        numbers = [int(item) for item in clean_ids]
        if numbers != list(range(numbers[0], numbers[0] + len(numbers))):
            raise ValueError(f"non-contiguous frame IDs for {sequence}")
        for start in range(0, len(clean_ids) - WINDOW_FRAMES + 1, STRIDE_FRAMES):
            frame_ids = tuple(clean_ids[start : start + WINDOW_FRAMES])
            result.append(
                Candidate(
                    sequence=sequence,
                    start_index=start,
                    frame_ids=frame_ids,
                    read_clean=lambda frame_id, sequence=sequence: clean_reader(sequence, frame_id),
                    read_albedo=lambda frame_id, sequence=sequence: albedo_reader(sequence, frame_id),
                )
            )
    if len(result) != EXPECTED_CANDIDATES:
        raise ValueError(f"expected {EXPECTED_CANDIDATES} candidates, found {len(result)}")
    return result
