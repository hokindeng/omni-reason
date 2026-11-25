from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    EXPECTED_FFMPEG_SHA256,
    EXPECTED_FFPROBE_SHA256,
    FRAMES_PER_SCENE,
    OUTPUT_CODEC,
    OUTPUT_CRF,
    OUTPUT_FPS,
    OUTPUT_HEIGHT,
    OUTPUT_PIXEL_FORMAT,
    OUTPUT_WIDTH,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def media_toolchain_identity() -> dict[str, dict[str, str]]:
    identity: dict[str, dict[str, str]] = {}
    for executable in ("ffmpeg", "ffprobe"):
        resolved = shutil.which(executable)
        if resolved is None:
            raise RuntimeError(f"required media executable is absent: {executable}")
        real_path = Path(resolved).resolve(strict=True)
        identity[executable] = {
            "path": str(real_path),
            "sha256": sha256_file(real_path),
        }
    return identity


def require_formal_media_toolchain(
    identity: dict[str, dict[str, str]],
) -> None:
    expected = {
        "ffmpeg": EXPECTED_FFMPEG_SHA256,
        "ffprobe": EXPECTED_FFPROBE_SHA256,
    }
    for executable, expected_sha256 in expected.items():
        observed = identity.get(executable, {}).get("sha256")
        if observed != expected_sha256:
            raise RuntimeError(
                f"formal media toolchain mismatch for {executable}: "
                f"expected {expected_sha256}, observed {observed}"
            )


def resize_frames(frames: np.ndarray) -> np.ndarray:
    import cv2

    return np.stack(
        [
            cv2.resize(
                frame,
                (OUTPUT_WIDTH, OUTPUT_HEIGHT),
                interpolation=cv2.INTER_AREA,
            )
            for frame in frames
        ],
        axis=0,
    ).astype(np.uint8, copy=False)


def write_video(frames: np.ndarray, destination: Path) -> None:
    expected = (FRAMES_PER_SCENE, OUTPUT_HEIGHT, OUTPUT_WIDTH, 3)
    if frames.shape != expected or frames.dtype != np.uint8:
        raise ValueError(f"video frames must be uint8 with shape {expected}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{OUTPUT_WIDTH}x{OUTPUT_HEIGHT}",
        "-r",
        str(OUTPUT_FPS),
        "-i",
        "pipe:0",
        "-an",
        "-map_metadata",
        "-1",
        "-c:v",
        OUTPUT_CODEC,
        "-preset",
        "veryfast",
        "-crf",
        str(OUTPUT_CRF),
        "-threads",
        "1",
        "-g",
        str(FRAMES_PER_SCENE),
        "-pix_fmt",
        OUTPUT_PIXEL_FORMAT,
        "-movflags",
        "+faststart",
        str(destination),
    ]
    subprocess.run(command, input=frames.tobytes(), check=True, capture_output=True)


def probe_video(path: Path) -> dict[str, Any]:
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, check=True, capture_output=True, text=True)
    stream = json.loads(result.stdout)["streams"][0]
    numerator, denominator = stream["avg_frame_rate"].split("/", 1)
    return {
        "file": path.name,
        "width": int(stream["width"]),
        "height": int(stream["height"]),
        "fps": float(numerator) / float(denominator),
        "num_frames": int(stream["nb_read_frames"]),
    }


def decode_video(path: Path) -> np.ndarray:
    import cv2

    capture = cv2.VideoCapture(str(path))
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if len(frames) != FRAMES_PER_SCENE:
        raise ValueError(f"decoded video must contain {FRAMES_PER_SCENE} frames: {path}")
    return np.stack(frames, axis=0)


def media_qc(encoded: Path, expected: np.ndarray) -> dict[str, Any]:
    decoded = decode_video(encoded)
    error = np.abs(decoded.astype(np.float32) - expected.astype(np.float32))
    frame_means = decoded.astype(np.float32).mean(axis=(1, 2, 3))
    frame_peaks = decoded.max(axis=(1, 2, 3))
    adjacent_mae = np.abs(np.diff(decoded.astype(np.float32), axis=0)).mean(
        axis=(1, 2, 3)
    )
    result = {
        "sha256": sha256_file(encoded),
        "bytes": encoded.stat().st_size,
        "decoded_mae_to_recipe_u8": float(error.mean()),
        "decoded_max_error_u8": float(error.max()),
        "minimum_frame_mean_u8": float(frame_means.min()),
        "minimum_frame_peak_u8": int(frame_peaks.min()),
        "maximum_adjacent_frame_mae_u8": float(adjacent_mae.max()),
    }
    return result
