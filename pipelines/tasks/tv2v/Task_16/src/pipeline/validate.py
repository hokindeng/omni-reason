"""Task-specific Task 16 validation in addition to the shared four-file core."""

from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from core import validate_sample

from .config import FPS, HOLD_FRAMES, PROMPT_TEMPLATE, TASK_ID, TASK_NAME


def _decode(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode {path}")
    frames: list[np.ndarray] = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"video has no decodable frames: {path}")
    return frames


def _psnr(left: np.ndarray, right: np.ndarray) -> float:
    error = float(np.mean((left.astype(np.float32) - right.astype(np.float32)) ** 2))
    return math.inf if error == 0 else 10.0 * math.log10((255.0**2) / error)


def _validate_container(path: Path) -> None:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,pix_fmt",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    videos = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(videos) != 1 or audio:
        raise ValueError("Task 16 video must contain exactly one video stream and no audio")
    if videos[0].get("codec_name") != "h264" or videos[0].get("pix_fmt") != "yuv420p":
        raise ValueError("Task 16 video must be H.264/yuv420p")


def validate_task16_sample(sample_directory: Path) -> dict[str, float]:
    validate_sample(sample_directory)
    metadata = json.loads(
        (sample_directory / "metadata.json").read_text(encoding="utf-8")
    )
    if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "v2v"}:
        raise ValueError("Task 16 task identity mismatch")
    optional = metadata.get("optional")
    if not isinstance(optional, dict):
        raise ValueError("Task 16 metadata.optional is required")
    n_sparse = optional.get("n_sparse_views")
    target_count = optional.get("target_num_frames")
    sparse_indices = optional.get("sparse_target_indices")
    if n_sparse not in {2, 3, 4, 5} or not isinstance(target_count, int):
        raise ValueError("invalid sparse/target counts")
    if not isinstance(sparse_indices, list) or len(sparse_indices) != n_sparse:
        raise ValueError("invalid sparse Target indices")
    expected_prompt = PROMPT_TEMPLATE.format(n=n_sparse, f=target_count)
    if (sample_directory / "prompt.txt").read_text(
        encoding="utf-8"
    ).strip() != expected_prompt:
        raise ValueError("prompt does not match the approved deterministic renderer")
    declared_input = metadata["media"]["input"]
    declared_target = metadata["media"]["target"]
    if (
        declared_input["fps"] != FPS
        or declared_target["fps"] != FPS
        or declared_input["num_frames"] != n_sparse * HOLD_FRAMES
        or declared_target["num_frames"] != target_count
        or declared_input["width"] != 640
        or declared_target["width"] != 640
        or declared_input["height"] != declared_target["height"]
    ):
        raise ValueError("media does not satisfy the approved Task 16 relationship")
    _validate_container(sample_directory / "input_video.mp4")
    _validate_container(sample_directory / "target_video.mp4")
    input_frames = _decode(sample_directory / "input_video.mp4")
    target_frames = _decode(sample_directory / "target_video.mp4")
    if (
        len(input_frames) != n_sparse * HOLD_FRAMES
        or len(target_frames) != target_count
    ):
        raise ValueError("decoded frame counts do not match Task 16 metadata")
    pair_psnr: list[float] = []
    hold_psnr: list[float] = []
    for sparse_position, target_position in enumerate(sparse_indices):
        reference = input_frames[sparse_position * HOLD_FRAMES]
        pair_psnr.append(_psnr(reference, target_frames[target_position]))
        for offset in range(1, HOLD_FRAMES):
            hold_psnr.append(
                _psnr(reference, input_frames[sparse_position * HOLD_FRAMES + offset])
            )
    minimum_pair_psnr = min(pair_psnr)
    minimum_hold_psnr = min(hold_psnr)
    # CRF-18 encodes the same source PNG twice; 30 dB is deliberately lossy-aware but fail-closed.
    if minimum_pair_psnr < 30.0 or minimum_hold_psnr < 35.0:
        raise ValueError(
            f"sparse/Target decoded agreement failed: pair={minimum_pair_psnr:.3f} dB, "
            f"hold={minimum_hold_psnr:.3f} dB"
        )
    return {
        "minimum_sparse_target_psnr_db": minimum_pair_psnr,
        "minimum_hold_psnr_db": minimum_hold_psnr,
    }
