"""Task-local four-file media validation and safe local writer."""
from __future__ import annotations

import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

from core.base import validate_metadata

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    metadata: dict[str, Any]


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(result["width"], result["height"], result["num_frames"]) <= 0:
        raise ValueError(f"Invalid video stream: {path}")
    return result


def validate_sample(destination: Path, *, expected_commit: str | None = None) -> None:
    destination = Path(destination)
    files = {path.name for path in destination.iterdir() if not path.name.startswith(".")}
    if files != EXPECTED_FILES or any((destination / name).stat().st_size <= 0 for name in files):
        raise ValueError(f"invalid four-file sample: {destination}")
    if not (destination / "prompt.txt").read_text(encoding="utf-8").strip():
        raise ValueError("empty prompt")
    metadata = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=destination.name,
        expected_commit=expected_commit,
        require_1_2=expected_commit is not None,
    )
    for role in ("input", "target"):
        observed = video_metadata(destination / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if observed[key] != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(observed["fps"] - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(sample: TaskSample, output_root: Path, *, expected_commit: str) -> Path:
    output_root = Path(output_root)
    destination = output_root / sample.sample_id
    if destination.exists():
        validate_sample(destination, expected_commit=expected_commit)
        return destination
    output_root.mkdir(parents=True, exist_ok=True)
    temporary_parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = temporary_parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, expected_commit=expected_commit)
        temporary.rename(destination)
        temporary_parent.rmdir()
    except Exception:
        shutil.rmtree(temporary_parent, ignore_errors=True)
        raise
    return destination
