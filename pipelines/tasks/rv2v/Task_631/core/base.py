"""RV2V Metadata 1.0 binding and atomic five-part sample publishing."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2

REPOSITORY_ROOT = Path(__file__).resolve().parents[4]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from reference.metadata_contract.core.base import (  # noqa: E402
    compute_sample_fingerprint,
    validate_sample_directory,
)


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    reference_map: Path
    prompt: str
    metadata: dict[str, Any]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    value = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(value.values()) <= 0:
        raise ValueError(f"invalid video properties: {path}: {value}")
    return value


def image_properties(path: Path) -> dict[str, int]:
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"unreadable image: {path}")
    height, width = image.shape[:2]
    return {"width": int(width), "height": int(height)}


def reference_asset(path: Path) -> dict[str, Any]:
    return {
        "path": "reference/t0_static_map.png",
        "mime_type": "image/png",
        "bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "properties": image_properties(path),
    }


def validate_media(directory: Path) -> None:
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} differs from Metadata")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps differs from Metadata")


def validate_sample(directory: Path, expected_commit: str) -> None:
    validate_sample_directory(directory, expected_commit=expected_commit)
    validate_media(directory)


def write_sample(sample: TaskSample, output_root: Path) -> tuple[Path, bool]:
    destination = output_root / sample.sample_id
    expected_commit = sample.metadata["pipeline"]["commit"]
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        reference_directory = temporary / "reference"
        reference_directory.mkdir()
        shutil.copy2(sample.reference_map, reference_directory / "t0_static_map.png")
        (temporary / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        parent.rmdir()
    except Exception:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return destination, False


def resolve_clean_commit() -> str:
    status = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    )
    if status.stdout:
        raise ValueError("formal generation requires a clean worktree")
    return subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
