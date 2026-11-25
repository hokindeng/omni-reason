"""Task-agnostic four-file media and local-write helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio

from .base import validate_metadata

REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video(path: str | Path) -> dict[str, int | float]:
    path = Path(path)
    reader = imageio.get_reader(path)
    try:
        frame_count = 0
        width = 0
        height = 0
        metadata = reader.get_meta_data()
        for frame in reader:
            if frame_count == 0:
                height, width = frame.shape[:2]
            elif frame.shape[:2] != (height, width):
                raise ValueError(f"video geometry changes during playback: {path}")
            frame_count += 1
    finally:
        reader.close()
    fps = float(metadata.get("fps", 0.0))
    if min(width, height, frame_count, fps) <= 0:
        raise ValueError(f"invalid or empty video: {path}")
    return {
        "width": int(width),
        "height": int(height),
        "fps": fps,
        "num_frames": int(frame_count),
    }


def validate_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    actual = (
        {path.name for path in sample_dir.iterdir()} if sample_dir.is_dir() else set()
    )
    if actual != REQUIRED_FILES:
        raise ValueError(
            f"expected exactly {sorted(REQUIRED_FILES)}, found {sorted(actual)}"
        )
    for name in REQUIRED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"canonical file is empty: {sample_dir / name}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("prompt.txt must not be empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    observed: dict[str, dict[str, int | float]] = {}
    for role in ("input", "target"):
        observed[role] = inspect_video(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[role][key]:
                raise ValueError(f"declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - float(observed[role]["fps"])) > 0.01:
            raise ValueError(f"declared {role} fps does not match video")
    return {
        "sample_id": sample_dir.name,
        "prompt": prompt,
        "metadata": metadata,
        "media": observed,
        "files": {
            name: {
                "bytes": (sample_dir / name).stat().st_size,
                "sha256": sha256_file(sample_dir / name),
            }
            for name in sorted(REQUIRED_FILES)
        },
    }


def write_sample(sample: TaskSample, output_root: str | Path) -> Path:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample.sample_id
    if destination.exists():
        raise FileExistsError(f"sample destination already exists: {destination}")
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root)
    )
    staging = staging_root / sample.sample_id
    staging.mkdir()
    try:
        shutil.copy2(sample.input_video, staging / "input_video.mp4")
        shutil.copy2(sample.target_video, staging / "target_video.mp4")
        (staging / "prompt.txt").write_text(
            sample.prompt.strip() + "\n",
            encoding="utf-8",
        )
        (staging / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            staging,
            expected_commit=sample.metadata["pipeline"]["commit"],
        )
        staging.rename(destination)
        staging_root.rmdir()
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return destination
