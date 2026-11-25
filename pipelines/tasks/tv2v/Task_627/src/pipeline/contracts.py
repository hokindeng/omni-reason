"""Task-specific four-file validation layered on the canonical metadata contract."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from core import validate_metadata
from .config import DATASET, FPS, FRAME_COUNT, PROMPT, RAW_S3_URI, TASK_ID, TASK_NAME

FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_video(path: str | Path) -> dict[str, int | float]:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    metadata = next(reader)
    reader.close()
    frames, seconds = imageio_ffmpeg.count_frames_and_secs(str(path))
    width, height = metadata["size"]
    return {"width": int(width), "height": int(height), "fps": float(frames) / float(seconds), "num_frames": int(frames)}


def validate_sample(sample_dir: str | Path, expected_commit: str, *, sample_id: str | None = None) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    names = tuple(sorted(path.name for path in sample_dir.iterdir() if path.is_file()))
    if names != tuple(sorted(FILES)):
        raise ValueError(f"{sample_dir}: expected exactly four canonical files")
    for name in FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"{sample_dir / name}: empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(metadata, sample_id=sample_id or sample_dir.name, expected_commit=expected_commit, require_1_2=True)
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("metadata task identity mismatch")
    if metadata["source"]["dataset"] != DATASET or metadata["source"]["uri"] != RAW_S3_URI:
        raise ValueError("metadata source identity/URI mismatch")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
        raise ValueError("prompt differs from the frozen task instruction")
    for role in ("input", "target"):
        observed = probe_video(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        if observed["num_frames"] != FRAME_COUNT:
            raise ValueError(f"{role} does not contain {FRAME_COUNT} frames")
        for key in ("width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} differs from metadata")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.05:
            raise ValueError(f"{role} fps differs from metadata")
        if abs(float(observed["fps"]) - FPS) > 0.05:
            raise ValueError(f"{role} fps differs from the task contract")
    return metadata
