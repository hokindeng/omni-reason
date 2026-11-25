"""Task 384 RV2V Metadata 1.0 and five-part sample helpers."""

from __future__ import annotations

import hashlib
import re
import subprocess
from pathlib import Path

from PIL import Image

from reference.metadata_contract.core.base import (
    compute_sample_fingerprint,
    validate_metadata,
    validate_sample_directory,
)


REFERENCE_PATH = "reference/annotation_layout.png"
EXPECTED_ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_metadata(path: Path) -> dict[str, int]:
    with Image.open(path) as image:
        image.verify()
    with Image.open(path) as image:
        return {"width": int(image.width), "height": int(image.height)}


def resolve_clean_commit(repository_root: str | Path) -> str:
    root = Path(repository_root)
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("HEAD is not a full lowercase commit")
    return commit


__all__ = [
    "EXPECTED_ROOT_ENTRIES",
    "REFERENCE_PATH",
    "compute_sample_fingerprint",
    "image_metadata",
    "resolve_clean_commit",
    "sha256_file",
    "validate_metadata",
    "validate_sample_directory",
]
