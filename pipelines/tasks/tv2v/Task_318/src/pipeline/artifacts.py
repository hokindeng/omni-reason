"""Atomic Task 318 four-file TV2V sample writing and task-specific validation."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np

from core.base import validate_metadata

from .config import FPS, HEIGHT, OUTPUT_FRAME_COUNT, WIDTH
from .media import decode_rgb, probe_video


EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def validate_sample(directory: Path, expected_commit: str | None = None) -> None:
    if not directory.is_dir():
        raise ValueError(f"sample directory does not exist: {directory}")
    observed = {path.name for path in directory.iterdir()}
    if observed != EXPECTED_FILES or any(path.is_dir() for path in directory.iterdir()):
        raise ValueError("Task 318 requires exactly the four canonical TV2V files")

    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    task = metadata["task"]
    if not re.fullmatch(
        rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}", directory.name
    ):
        raise ValueError("sample_id is not canonical")

    input_media = probe_video(directory / "input_video.mp4")
    target_media = probe_video(directory / "target_video.mp4")
    declared_input = {
        key: value for key, value in metadata["media"]["input"].items() if key != "file"
    }
    declared_target = {
        key: value for key, value in metadata["media"]["target"].items() if key != "file"
    }
    if input_media != target_media or input_media != declared_input or target_media != declared_target:
        raise ValueError("Input and Target must be frame-aligned with declared media")
    if input_media["num_frames"] != OUTPUT_FRAME_COUNT:
        raise ValueError("Input/Target frame count differs from Task 318 contract")
    if (
        input_media["width"] != WIDTH
        or input_media["height"] != HEIGHT
        or input_media["fps"] != float(FPS)
    ):
        raise ValueError("Input/Target geometry or FPS differs from Task 318 contract")

    input_frames = decode_rgb(directory / "input_video.mp4")
    target_frames = decode_rgb(directory / "target_video.mp4")
    affected_deltas = [
        float(np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16))))
        for left, right in zip(input_frames, target_frames, strict=True)
    ]
    if float(np.mean(affected_deltas)) < 0.5 or float(np.std(affected_deltas)) < 0.01:
        raise ValueError("flare-affected Input is not materially and temporally distinct")


def publish_atomic_sample(
    staged: Path,
    output_root: Path,
    expected_commit: str,
) -> tuple[Path, bool]:
    destination = output_root / staged.name
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    holder = Path(tempfile.mkdtemp(prefix=f".{staged.name}-", dir=output_root))
    temporary = holder / staged.name
    try:
        shutil.copytree(staged, temporary)
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        holder.rmdir()
    except Exception:
        shutil.rmtree(holder, ignore_errors=True)
        raise
    return destination, False
