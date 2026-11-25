"""Atomic four-file sample writing and no-overwrite validation for Task 135."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from core import validate_metadata

from .config import PROMPT_BYTES
from .video import VideoFacts, validate_existing_video

EXPECTED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


def canonical_metadata_bytes(metadata: dict[str, Any]) -> bytes:
    return (json.dumps(metadata, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _visible_files(destination: Path) -> set[str]:
    return {
        path.name for path in destination.iterdir() if not path.name.startswith(".")
    }


def _validate_bytes(
    destination: Path,
    *,
    expected_metadata: dict[str, Any],
    expected_commit: str,
    input_facts: VideoFacts,
    target_facts: VideoFacts,
) -> None:
    if _visible_files(destination) != EXPECTED_FILES:
        raise ValueError(f"sample does not contain exactly four files: {destination}")
    if (destination / "prompt.txt").read_bytes() != PROMPT_BYTES:
        raise ValueError(f"sample Prompt bytes differ: {destination}")
    metadata_bytes = (destination / "metadata.json").read_bytes()
    if metadata_bytes != canonical_metadata_bytes(expected_metadata):
        raise ValueError(f"written metadata bytes differ: {destination}")
    validate_metadata(
        json.loads(metadata_bytes),
        sample_id=destination.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    for filename, facts in (
        ("input_video.mp4", input_facts),
        ("target_video.mp4", target_facts),
    ):
        path = destination / filename
        if path.stat().st_size != facts.bytes or _sha256(path) != facts.sha256:
            raise ValueError(f"written {filename} bytes differ: {destination}")


def validate_sample(
    destination: Path,
    *,
    input_frames: tuple[np.ndarray, ...],
    target_frames: tuple[np.ndarray, ...],
    expected_metadata: dict[str, Any],
    expected_commit: str,
) -> tuple[VideoFacts, VideoFacts]:
    if _visible_files(destination) != EXPECTED_FILES:
        raise FileExistsError(
            f"existing sample does not contain exactly four files: {destination}"
        )
    if any((destination / filename).stat().st_size <= 0 for filename in EXPECTED_FILES):
        raise FileExistsError(f"existing sample contains an empty file: {destination}")
    if (destination / "prompt.txt").read_bytes() != PROMPT_BYTES:
        raise FileExistsError(
            f"existing Prompt differs and will not be overwritten: {destination}"
        )
    metadata_bytes = (destination / "metadata.json").read_bytes()
    if metadata_bytes != canonical_metadata_bytes(expected_metadata):
        raise FileExistsError(
            f"existing metadata differs and will not be overwritten: {destination}"
        )
    validate_metadata(
        json.loads(metadata_bytes),
        sample_id=destination.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    return (
        validate_existing_video(
            destination / "input_video.mp4", input_frames, role="input"
        ),
        validate_existing_video(
            destination / "target_video.mp4", target_frames, role="target"
        ),
    )


def write_sample(
    *,
    destination: Path,
    input_frames: tuple[np.ndarray, ...],
    target_frames: tuple[np.ndarray, ...],
    input_video: Path,
    target_video: Path,
    metadata: dict[str, Any],
    expected_commit: str,
    input_facts: VideoFacts,
    target_facts: VideoFacts,
) -> tuple[VideoFacts, VideoFacts]:
    if destination.exists():
        return validate_sample(
            destination,
            input_frames=input_frames,
            target_frames=target_frames,
            expected_metadata=metadata,
            expected_commit=expected_commit,
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(
        tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent)
    )
    temporary = temporary_parent / destination.name
    temporary.mkdir()
    try:
        shutil.copy2(input_video, temporary / "input_video.mp4")
        shutil.copy2(target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_bytes(PROMPT_BYTES)
        (temporary / "metadata.json").write_bytes(canonical_metadata_bytes(metadata))
        _validate_bytes(
            temporary,
            expected_metadata=metadata,
            expected_commit=expected_commit,
            input_facts=input_facts,
            target_facts=target_facts,
        )
        temporary.rename(destination)
        temporary_parent.rmdir()
        return input_facts, target_facts
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
