"""RealEstate10K archive inventory and strict pose-record parsing."""

from __future__ import annotations

import io
import math
import tarfile
import tempfile
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from .config import RAW_ARCHIVE_URI
from .mapping import CandidateRejected, video_id_from_url


@dataclass(frozen=True)
class SourceCandidate:
    ordinal: int
    clip_id: str
    member_name: str
    youtube_url: str
    video_id: str
    timestamps_us: tuple[int, ...]


class RealEstate10KArchive(AbstractContextManager["RealEstate10KArchive"]):
    def __init__(
        self, archive_path: Path | None = None, archive_uri: str = RAW_ARCHIVE_URI
    ) -> None:
        self.archive_path = archive_path
        self.archive_uri = archive_uri
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        self._tar: tarfile.TarFile | None = None

    def __enter__(self) -> "RealEstate10KArchive":
        path = self.archive_path
        if path is None:
            parsed = urlparse(self.archive_uri)
            if parsed.scheme != "s3" or not parsed.netloc:
                raise ValueError("archive URI must be s3://")
            self._temporary = tempfile.TemporaryDirectory(prefix="task16-raw-")
            path = Path(self._temporary.name) / "RealEstate10K.tar.gz"
            try:
                import boto3
            except ImportError as exc:
                raise RuntimeError(
                    "boto3 is required to read the default Raw archive"
                ) from exc
            boto3.client("s3", region_name="us-east-2").download_file(
                parsed.netloc, parsed.path.lstrip("/"), str(path)
            )
        if not path.is_file():
            raise FileNotFoundError(path)
        self._tar = tarfile.open(path, "r:gz")
        return self

    def __exit__(self, exc_type, exc, traceback) -> None:
        if self._tar is not None:
            self._tar.close()
        if self._temporary is not None:
            self._temporary.cleanup()

    def member_names(self) -> list[str]:
        if self._tar is None:
            raise RuntimeError("archive is not open")
        return sorted(
            member.name
            for member in self._tar.getmembers()
            if member.isfile()
            and member.name.startswith("RealEstate10K/train/")
            and member.name.endswith(".txt")
        )

    def parse_candidate(self, member_name: str, ordinal: int) -> SourceCandidate:
        if self._tar is None:
            raise RuntimeError("archive is not open")
        extracted = self._tar.extractfile(member_name)
        if extracted is None:
            raise CandidateRejected("malformed_pose_row")
        try:
            text = io.TextIOWrapper(extracted, encoding="utf-8").read()
        except UnicodeDecodeError as exc:
            raise CandidateRejected("malformed_pose_row") from exc
        lines = text.splitlines()
        if not lines:
            raise CandidateRejected("invalid_url")
        youtube_url = lines[0].strip()
        video_id = video_id_from_url(youtube_url)
        timestamps: list[int] = []
        malformed = False
        for line in lines[1:]:
            fields = line.split()
            if len(fields) != 19:
                malformed = True
                continue
            try:
                int_timestamp = int(fields[0])
                values = tuple(float(value) for value in fields[1:])
            except ValueError:
                malformed = True
                continue
            if int_timestamp < 0 or any(not math.isfinite(value) for value in values):
                malformed = True
                continue
            timestamps.append(int_timestamp)
        reasons: list[str] = []
        if malformed or not timestamps:
            reasons.append("malformed_pose_row")
        if timestamps and any(
            right <= left for left, right in zip(timestamps, timestamps[1:])
        ):
            reasons.append("non_increasing_raw_timestamp")
        if reasons:
            raise CandidateRejected(*reasons)
        clip_id = f"train/{Path(member_name).stem}"
        return SourceCandidate(
            ordinal=ordinal,
            clip_id=clip_id,
            member_name=member_name,
            youtube_url=youtube_url,
            video_id=video_id,
            timestamps_us=tuple(timestamps),
        )
