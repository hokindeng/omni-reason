"""Verified full-source cache entries for Task 16 retrieval handoff."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from .mapping import CandidateRejected
from .source import SourceCandidate

SOURCE_CACHE_SCHEMA = "task16-full-source-cache/1"
SOURCE_CACHE_DISABLED = "disabled"
SOURCE_CACHE_REQUIRED = "required"
SOURCE_CACHE_POLICIES = (SOURCE_CACHE_DISABLED, SOURCE_CACHE_REQUIRED)


@dataclass(frozen=True)
class SourceCacheEntry:
    path: Path
    sha256: str
    bytes: int
    format_id: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _reject_unavailable() -> None:
    raise CandidateRejected("source_unavailable")


def load_source_cache_entry(
    cache_root: Path, candidate: SourceCandidate
) -> SourceCacheEntry:
    """Load one immutable, exact-ID full-source cache entry or fail closed."""
    entry_root = cache_root / candidate.video_id
    manifest_path = entry_root / "manifest.json"
    if (
        not entry_root.is_dir()
        or entry_root.is_symlink()
        or not manifest_path.is_file()
        or manifest_path.is_symlink()
    ):
        _reject_unavailable()
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        _reject_unavailable()
    if manifest.get("schema") != SOURCE_CACHE_SCHEMA:
        _reject_unavailable()
    if (
        manifest.get("video_id") != candidate.video_id
        or manifest.get("resolved_video_id") != candidate.video_id
    ):
        raise CandidateRejected("source_id_mismatch")
    if manifest.get("full_source_video") is not True:
        _reject_unavailable()
    media_file = manifest.get("media_file")
    if (
        not isinstance(media_file, str)
        or not media_file
        or Path(media_file).name != media_file
    ):
        _reject_unavailable()
    media_path = entry_root / media_file
    if not media_path.is_file() or media_path.is_symlink():
        _reject_unavailable()
    expected_bytes = manifest.get("bytes")
    expected_sha256 = manifest.get("sha256")
    format_id = manifest.get("format_id")
    if (
        not isinstance(expected_bytes, int)
        or expected_bytes < 1
        or media_path.stat().st_size != expected_bytes
        or not isinstance(expected_sha256, str)
        or len(expected_sha256) != 64
        or any(character not in "0123456789abcdef" for character in expected_sha256)
        or not isinstance(format_id, str)
        or not format_id
    ):
        _reject_unavailable()
    if sha256_file(media_path) != expected_sha256:
        _reject_unavailable()
    return SourceCacheEntry(
        path=media_path,
        sha256=expected_sha256,
        bytes=expected_bytes,
        format_id=format_id,
    )


def publish_source_cache_entry(
    cache_root: Path,
    candidate: SourceCandidate,
    source_path: Path,
    *,
    resolved_video_id: str,
    format_id: str,
) -> SourceCacheEntry:
    """Atomically publish a verified full-source file; never overwrite an entry."""
    if resolved_video_id != candidate.video_id:
        raise CandidateRejected("source_id_mismatch")
    if not source_path.is_file() or source_path.is_symlink() or not format_id:
        _reject_unavailable()
    cache_root.mkdir(parents=True, exist_ok=True)
    destination = cache_root / candidate.video_id
    if destination.exists():
        return load_source_cache_entry(cache_root, candidate)
    suffix = source_path.suffix.lower()
    allowed_suffix_characters = ".abcdefghijklmnopqrstuvwxyz0123456789"
    if not suffix or any(
        character not in allowed_suffix_characters for character in suffix
    ):
        suffix = ".bin"
    with tempfile.TemporaryDirectory(
        prefix=f".{candidate.video_id}-", dir=cache_root
    ) as temporary:
        temporary_root = Path(temporary)
        media_name = f"source{suffix}"
        media_path = temporary_root / media_name
        shutil.copyfile(source_path, media_path)
        source_bytes = media_path.stat().st_size
        source_sha256 = sha256_file(media_path)
        manifest = {
            "schema": SOURCE_CACHE_SCHEMA,
            "video_id": candidate.video_id,
            "resolved_video_id": resolved_video_id,
            "media_file": media_name,
            "sha256": source_sha256,
            "bytes": source_bytes,
            "format_id": format_id,
            "full_source_video": True,
        }
        manifest_path = temporary_root / "manifest.json"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        try:
            os.rename(temporary_root, destination)
        except FileExistsError:
            return load_source_cache_entry(cache_root, candidate)
    return load_source_cache_entry(cache_root, candidate)
