"""Task_146 manifest, annotation, and archive access."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path
from urllib.parse import urlparse

import boto3


def download_s3(uri: str, destination: Path) -> Path:
    parsed = urlparse(uri)
    destination.parent.mkdir(parents=True, exist_ok=True)
    boto3.client("s3").download_file(parsed.netloc, parsed.path.lstrip("/"), str(destination))
    return destination


def load_video_ids(manifest: Path) -> list[str]:
    payload = json.loads(manifest.read_text())
    ids = payload.get("selected_video_ids")
    if payload.get("selected_count") != 1000 or not isinstance(ids, list) or len(ids) != 1000:
        raise ValueError("manifest is not the frozen 1,000-video selection")
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate video ID in manifest")
    return [str(item) for item in ids]


def load_annotations(archive: Path) -> dict:
    with zipfile.ZipFile(archive) as source:
        json_members = [name for name in source.namelist() if name.endswith(".json")]
        if len(json_members) != 1:
            raise ValueError("annotation archive must contain exactly one JSON")
        return json.loads(source.read(json_members[0]))


def video_members(archive: Path) -> dict[str, str]:
    with zipfile.ZipFile(archive) as source:
        members = {
            Path(name).stem: name
            for name in source.namelist()
            if not name.endswith("/") and name.lower().endswith(".mp4")
        }
    return members


def extract_video(archive: Path, member: str, destination: Path) -> None:
    with zipfile.ZipFile(archive) as source:
        info = source.getinfo(member)
        if info.file_size <= 0:
            raise ValueError(f"empty video member: {member}")
        destination.write_bytes(source.read(info))
