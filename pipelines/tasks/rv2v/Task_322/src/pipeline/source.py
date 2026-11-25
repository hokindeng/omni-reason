from __future__ import annotations

import hashlib
from pathlib import Path

from .config import DatasetSpec


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_archive(path: str | Path, spec: DatasetSpec) -> Path:
    archive = Path(path)
    if not archive.is_file() or archive.is_symlink():
        raise ValueError(f"Raw archive is not a regular file: {archive}")
    if archive.stat().st_size != spec.archive_bytes:
        raise ValueError(f"{spec.key} Raw archive byte count mismatch")
    if sha256_file(archive) != spec.archive_sha256:
        raise ValueError(f"{spec.key} Raw archive SHA-256 mismatch")
    return archive


def require_nonempty_test_archive(path: str | Path) -> Path:
    archive = Path(path)
    if not archive.is_file() or archive.is_symlink() or archive.stat().st_size <= 0:
        raise ValueError("non-formal test archive must be a non-empty regular file")
    return archive
