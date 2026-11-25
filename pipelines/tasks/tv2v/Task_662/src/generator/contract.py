"""Task-specific four-file, hashing, and preview helpers."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

from core.base import FULL_COMMIT, resolve_clean_commit, validate_metadata


FOUR_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_sample_directory(
    sample_dir: str | Path,
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    expected_prompt: str | None = None,
) -> dict[str, Any]:
    path = Path(sample_dir)
    if not path.is_dir():
        raise ValueError(f"sample directory does not exist: {path}")
    names = {item.name for item in path.iterdir()}
    if names != FOUR_FILES:
        raise ValueError(f"{path} does not contain exactly four canonical files")
    for name in FOUR_FILES:
        item = path / name
        if not item.is_file() or item.is_symlink() or item.stat().st_size <= 0:
            raise ValueError(f"{item} must be a non-empty regular file")
    if expected_prompt is not None:
        prompt = (path / "prompt.txt").read_text(encoding="utf-8")
        if prompt != expected_prompt:
            raise ValueError("Prompt bytes do not match task contract")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id or path.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    return metadata


def resolve_commit(repository_root: str | Path, *, allow_dirty: bool) -> str:
    if not allow_dirty:
        return resolve_clean_commit(repository_root)
    result = subprocess.run(
        ["git", "-C", str(repository_root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit
