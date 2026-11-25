"""Frame decoding, H.264 encoding, and decoded-frame audits."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg
import numpy as np


def decode_rgb(raw: bytes, label: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"could not decode {label}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_video(frames: Iterable[tuple[np.ndarray, str]], path: Path, fps: float, crf: int) -> tuple[int, int, int]:
    writer = None
    count = width = height = 0
    try:
        for frame, frame_id in frames:
            if frame.ndim != 3 or frame.shape[2] != 3:
                raise ValueError(f"invalid RGB frame at {frame_id}")
            current_height, current_width = frame.shape[:2]
            if writer is None:
                width, height = current_width, current_height
                if width % 2 or height % 2:
                    raise ValueError("H.264 yuv420p requires even geometry")
                writer = imageio_ffmpeg.write_frames(
                    str(path),
                    size=(width, height),
                    fps=fps,
                    codec="libx264",
                    pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p",
                    output_params=["-movflags", "+faststart", "-crf", str(crf), "-g", "24"],
                    macro_block_size=1,
                )
                writer.send(None)
            elif (current_width, current_height) != (width, height):
                raise ValueError(f"resolution changes at frame {frame_id}")
            writer.send(frame.tobytes())
            count += 1
    finally:
        if writer is not None:
            writer.close()
    if count == 0:
        raise ValueError("cannot encode an empty video")
    return count, width, height


def decoded_psnr(video_path: Path, references: Iterable[np.ndarray]) -> dict[str, float | int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode video: {video_path}")
    count = 0
    minimum = float("inf")
    try:
        for reference in references:
            ok, frame = capture.read()
            if not ok:
                raise ValueError(f"decoded video ended at frame {count}")
            actual = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if actual.shape != reference.shape:
                raise ValueError(f"decoded shape mismatch at frame {count}")
            mse = float(np.mean((actual.astype(np.float32) - reference.astype(np.float32)) ** 2))
            psnr = float("inf") if mse == 0 else float(10 * np.log10((255.0 ** 2) / mse))
            minimum = min(minimum, psnr)
            count += 1
        if capture.read()[0]:
            raise ValueError("decoded video contains extra frames")
    finally:
        capture.release()
    if minimum < 28.0:
        raise ValueError(f"decoded PSNR below 28 dB: {minimum:.3f}")
    return {"frames": count, "minimum_psnr_db": minimum}

