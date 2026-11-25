"""Task-local four-file and hashing helpers around canonical Metadata 1.2."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from core.base import validate_metadata


FOUR_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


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
    expected_commit: str,
    expected_prompt: str,
) -> dict[str, Any]:
    path = Path(sample_dir)
    names = {item.name for item in path.iterdir() if item.is_file()}
    if names != FOUR_FILES:
        raise ValueError(f"{path} does not contain exactly the canonical four files")
    for name in FOUR_FILES:
        if (path / name).stat().st_size <= 0:
            raise ValueError(f"{path / name} is empty")
    if (path / "prompt.txt").read_bytes() != expected_prompt.encode("utf-8"):
        raise ValueError("Prompt bytes do not match the exact trimmed human message")
    metadata = json.loads((path / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id or path.name,
        expected_commit=expected_commit,
        require_1_2=True,
        canonical_order=True,
    )
    return metadata
