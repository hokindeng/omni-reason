"""Task-local four-file and media relationship validation."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
from core.base import validate_metadata


def _probe(path: Path) -> dict:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    try:
        return {
            "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
            "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fps": float(capture.get(cv2.CAP_PROP_FPS)),
            "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
        }
    finally:
        capture.release()


def validate_sample(
    sample_dir: Path, *, expected_commit: str, expected_sample_id: str | None = None
) -> dict:
    expected = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}
    files = {item.name for item in sample_dir.iterdir() if item.is_file()}
    if files != expected or any((sample_dir / name).stat().st_size == 0 for name in expected):
        raise ValueError("sample must contain exactly four non-empty files")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=expected_sample_id or sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    for role in ("input", "target"):
        observed = _probe(sample_dir / metadata["media"][role]["file"])
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if observed[key] != declared[key]:
                raise ValueError(f"{role} {key} mismatch")
        if abs(observed["fps"] - declared["fps"]) > 0.01:
            raise ValueError(f"{role} fps mismatch")
    return metadata
