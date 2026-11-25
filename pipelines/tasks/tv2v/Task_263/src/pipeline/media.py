"""Deterministic H.264 encoding and four-file sample I/O."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio_ffmpeg
from core.base import validate_metadata

EXPECTED_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


def encode(frames: list[Path], destination: Path, fps: int) -> dict[str, int | float]:
    if not frames:
        raise ValueError("cannot encode an empty frame sequence")
    first = cv2.imread(str(frames[0]), cv2.IMREAD_COLOR)
    if first is None:
        raise ValueError(f"unreadable frame: {frames[0]}")
    height, width = first.shape[:2]
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame_path in frames:
            frame = cv2.imread(str(frame_path), cv2.IMREAD_COLOR)
            if frame is None or frame.shape[:2] != (height, width):
                raise ValueError(f"invalid or inconsistent frame: {frame_path}")
            process.stdin.write(frame.tobytes())
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("ffmpeg encoding failed")
    except Exception:
        process.kill()
        process.wait()
        destination.unlink(missing_ok=True)
        raise
    return {"width": width, "height": height, "fps": fps, "num_frames": len(frames)}


def video_properties(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    properties = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(properties.values()) <= 0:
        raise ValueError(f"invalid video properties: {path}")
    return properties


def validate_sample(directory: Path, expected_commit: str) -> None:
    files = {item.name for item in directory.iterdir() if not item.name.startswith(".")}
    if files != EXPECTED_FILES:
        raise ValueError(f"invalid four-file sample: {sorted(files)}")
    if any((directory / name).stat().st_size == 0 for name in EXPECTED_FILES):
        raise ValueError("sample contains an empty file")
    if (directory / "prompt.txt").read_text(encoding="utf-8") != (
        (directory / "prompt.txt").read_text(encoding="utf-8").strip() + "\n"
    ):
        raise ValueError("prompt must have one normalized trailing newline")
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=directory.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    for role in ("input", "target"):
        observed = video_properties(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")
    keys = ("width", "height", "fps", "num_frames")
    left = {key: metadata["media"]["input"][key] for key in keys}
    right = {key: metadata["media"]["target"][key] for key in keys}
    if left != right:
        raise ValueError("input/target timing or geometry mismatch")


def publish_sample(
    output_root: Path,
    sample_id: str,
    input_video: Path,
    target_video: Path,
    prompt: str,
    metadata: dict,
    expected_commit: str,
) -> tuple[Path, bool]:
    destination = output_root / sample_id
    if destination.exists():
        validate_sample(destination, expected_commit)
        existing = json.loads((destination / "metadata.json").read_text(encoding="utf-8"))
        if existing["source"] != metadata["source"]:
            raise ValueError("existing sample source identity differs from requested sample")
        if (
            existing["identity"]["sample_fingerprint"]
            != metadata["identity"]["sample_fingerprint"]
        ):
            raise ValueError(
                "existing sample fingerprint differs from requested logical sample"
            )
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f".{sample_id}-", dir=output_root))
    temporary = parent / sample_id
    temporary.mkdir()
    try:
        shutil.copy2(input_video, temporary / "input_video.mp4")
        shutil.copy2(target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(prompt.strip() + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        parent.rmdir()
    except Exception:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return destination, False
