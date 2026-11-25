"""Download, verify, and discover paired REVIDE Indoor sequences."""
from __future__ import annotations

import hashlib
import re
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

from .config import ARCHIVE_SHA256, RAW_S3_URI

_FRAME_NAME = re.compile(r"^\d{5}\.JPG$")
_SPLIT_RANK = {"Train": 0, "Test": 1}


@dataclass(frozen=True)
class SequenceSource:
    split: str
    sequence: str
    frame_names: tuple[str, ...]
    input_members: tuple[str, ...]
    target_members: tuple[str, ...]

    @property
    def stable_key(self) -> str:
        return f"{self.split}/{self.sequence}"

    @property
    def sort_key(self) -> tuple[int, str]:
        return (_SPLIT_RANK[self.split], self.sequence)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _source_parts(member: str) -> tuple[str, str, str, str] | None:
    path = PurePosixPath(member)
    parts = path.parts
    for index, split in enumerate(parts):
        if split not in _SPLIT_RANK or len(parts) != index + 4:
            continue
        role, sequence, frame_name = parts[index + 1:index + 4]
        if role in {"hazy", "gt"} and sequence and _FRAME_NAME.fullmatch(frame_name):
            return split, role, sequence, frame_name
    return None


def _discover(archive: zipfile.ZipFile) -> list[SequenceSource]:
    members = archive.namelist()
    if len(members) != len(set(members)):
        raise ValueError("REVIDE ZIP contains duplicate member names")
    grouped: dict[tuple[str, str], dict[str, dict[str, str]]] = {}
    for member in sorted(members):
        parts = _source_parts(member)
        if parts is None:
            continue
        split, role, sequence, frame_name = parts
        role_members = grouped.setdefault((split, sequence), {"hazy": {}, "gt": {}})[role]
        if frame_name in role_members:
            raise ValueError(f"duplicate {role} frame for {split}/{sequence}: {frame_name}")
        role_members[frame_name] = member

    sequences: list[SequenceSource] = []
    for (split, sequence), roles in grouped.items():
        input_names = sorted(roles["hazy"])
        target_names = sorted(roles["gt"])
        if input_names != target_names or not input_names:
            raise ValueError(
                f"hazy/gt frame-name mismatch for {split}/{sequence}: "
                f"hazy={len(input_names)} gt={len(target_names)}"
            )
        expected = [f"{index:05d}.JPG" for index in range(len(input_names))]
        if input_names != expected:
            raise ValueError(f"non-continuous frame names for {split}/{sequence}")
        sequences.append(SequenceSource(
            split=split,
            sequence=sequence,
            frame_names=tuple(input_names),
            input_members=tuple(roles["hazy"][name] for name in input_names),
            target_members=tuple(roles["gt"][name] for name in input_names),
        ))
    sequences.sort(key=lambda sequence: sequence.sort_key)
    if not sequences:
        raise ValueError("no paired REVIDE Indoor sequences found in ZIP")
    return sequences


class DatasetArchive:
    """Context manager for a verified local or S3-hosted official ZIP."""

    def __init__(
        self,
        dataset_path: Path | None = None,
        dataset_uri: str = RAW_S3_URI,
        expected_sha256: str = ARCHIVE_SHA256,
    ) -> None:
        self.dataset_path = Path(dataset_path).expanduser().resolve() if dataset_path else None
        self.dataset_uri = dataset_uri
        self.expected_sha256 = expected_sha256
        self.path: Path | None = None
        self.archive: zipfile.ZipFile | None = None
        self.sequences: list[SequenceSource] = []
        self._temporary: tempfile.TemporaryDirectory[str] | None = None

    def __enter__(self) -> "DatasetArchive":
        if self.dataset_path is None:
            parsed = urlparse(self.dataset_uri)
            if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
                raise ValueError(f"invalid Raw S3 URI: {self.dataset_uri}")
            self._temporary = tempfile.TemporaryDirectory(prefix="task121-raw-")
            self.path = Path(self._temporary.name) / "REVIDE_inside.zip"
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError("boto3 is required to download the Raw archive") from exc
            boto3.client("s3", region_name="us-east-2").download_file(
                parsed.netloc, parsed.path.lstrip("/"), str(self.path)
            )
        else:
            self.path = self.dataset_path
        if not self.path.is_file():
            raise FileNotFoundError(f"dataset ZIP does not exist: {self.path}")
        observed_sha256 = _sha256(self.path)
        if observed_sha256 != self.expected_sha256:
            raise ValueError(
                f"archive SHA-256 mismatch: expected {self.expected_sha256}, observed {observed_sha256}"
            )
        try:
            self.archive = zipfile.ZipFile(self.path)
            bad_member = self.archive.testzip()
            if bad_member is not None:
                raise ValueError(f"ZIP CRC failure at member: {bad_member}")
            self.sequences = _discover(self.archive)
        except Exception:
            self.close()
            raise
        return self

    def read_input(self, sequence: SequenceSource, index: int) -> bytes:
        if self.archive is None:
            raise RuntimeError("dataset archive is not open")
        return self.archive.read(sequence.input_members[index])

    def read_target(self, sequence: SequenceSource, index: int) -> bytes:
        if self.archive is None:
            raise RuntimeError("dataset archive is not open")
        return self.archive.read(sequence.target_members[index])

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()
            self.archive = None
        if self._temporary is not None:
            self._temporary.cleanup()
            self._temporary = None

    def __exit__(self, exc_type, exc, traceback) -> None:
        self.close()
