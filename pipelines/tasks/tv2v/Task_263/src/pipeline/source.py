"""Task_263 frozen manifest loading, selective S3 retrieval, and safe extraction."""

from __future__ import annotations

import json
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from urllib.parse import urlparse

import boto3

from .config import MANIFEST_URI, RAW_PREFIX


@dataclass(frozen=True)
class Candidate:
    index: int
    video_id: str
    visit_id: str
    split: str
    content_length: int
    etag: str

    @property
    def archive_key(self) -> str:
        return f"archives/{self.split}/{self.video_id}.zip"

    @property
    def source_uri(self) -> str:
        return RAW_PREFIX + self.archive_key


def _s3_parts(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def download_s3(uri: str, destination: Path) -> Path:
    bucket, key = _s3_parts(uri)
    destination.parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(bucket, key, str(destination))
    return destination


def download_manifest(destination: Path) -> Path:
    return download_s3(MANIFEST_URI, destination)


def load_candidates(manifest_path: Path) -> list[Candidate]:
    payload = json.loads(manifest_path.read_text())
    selected = payload.get("selected")
    if (
        payload.get("requested_count") != 1000
        or not isinstance(selected, list)
        or len(selected) != 1000
    ):
        raise ValueError("manifest is not the frozen 1,000-capture selection")
    candidates = []
    seen = set()
    for index, item in enumerate(selected):
        video_id = str(item["video_id"])
        if video_id in seen:
            raise ValueError(f"duplicate source ID: {video_id}")
        seen.add(video_id)
        visit_id = str(item.get("visit_id", "NA")).strip() or "NA"
        candidates.append(
            Candidate(
                index=index,
                video_id=video_id,
                visit_id=visit_id,
                split=str(item["fold"]),
                content_length=int(item["content_length"]),
                etag=str(item["etag"]).strip('"'),
            )
        )
    return candidates


def obtain_archive(
    candidate: Candidate, archives: Path, download_raw: bool
) -> tuple[Path, bool]:
    local = archives / candidate.split / f"{candidate.video_id}.zip"
    downloaded = False
    if not local.exists():
        flat = archives / f"{candidate.video_id}.zip"
        if flat.exists():
            local = flat
    if not local.exists():
        if not download_raw:
            raise FileNotFoundError(
                f"Raw archive not found: {local}; pass --download-raw for selective S3 retrieval"
            )
        download_s3(candidate.source_uri, local)
        downloaded = True
    try:
        if local.stat().st_size != candidate.content_length:
            raise ValueError(
                f"archive byte count mismatch for {candidate.video_id}: "
                f"{local.stat().st_size} != {candidate.content_length}"
            )
        with zipfile.ZipFile(local) as archive:
            bad = archive.testzip()
            if bad is not None:
                raise ValueError(f"archive CRC failure for {candidate.video_id}: {bad}")
    except Exception:
        if downloaded:
            local.unlink(missing_ok=True)
        raise
    return local, downloaded


def safe_extract(archive_path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            relative = PurePosixPath(member.filename)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError(f"unsafe ZIP member: {member.filename}")
            target = destination.joinpath(*relative.parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, target.open("wb") as sink:
                shutil.copyfileobj(source, sink)
