"""Decode paired PNG files and encode aligned H.264 videos."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple

import cv2
import imageio_ffmpeg
import numpy as np

MIN_ROUND_TRIP_PSNR_DB = 30.0


def decode_png(raw: bytes, label: str) -> np.ndarray:
    """Decode one source PNG fail-closed into an RGB uint8 array."""
    image = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not decode {label}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def write_video_pair(
    pairs: Iterable[Tuple[bytes, bytes, str]], input_path: Path, target_path: Path, fps: float
) -> tuple[int, int, int]:
    input_writer = target_writer = None
    frame_count = width = height = 0
    try:
        for input_raw, target_raw, frame_id in pairs:
            input_frame = decode_png(input_raw, f"input frame {frame_id}")
            target_frame = decode_png(target_raw, f"target frame {frame_id}")
            if input_frame.shape != target_frame.shape:
                raise ValueError(f"Input/target shape mismatch at frame {frame_id}")
            if input_frame.ndim != 3 or input_frame.shape[2] != 3:
                raise ValueError(f"Expected RGB frame at {frame_id}")
            current_height, current_width = input_frame.shape[:2]
            if input_writer is None:
                width, height = current_width, current_height
                if width % 2 or height % 2:
                    raise ValueError("H.264 yuv420p output requires even dimensions")
                writer_args = dict(
                    size=(width, height), fps=fps, codec="libx264", pix_fmt_in="rgb24",
                    pix_fmt_out="yuv420p", macro_block_size=1,
                    output_params=["-movflags", "+faststart", "-crf", "18"],
                )
                input_writer = imageio_ffmpeg.write_frames(str(input_path), **writer_args)
                target_writer = imageio_ffmpeg.write_frames(str(target_path), **writer_args)
                input_writer.send(None)
                target_writer.send(None)
            elif (current_width, current_height) != (width, height):
                raise ValueError(f"Resolution changes at frame {frame_id}")
            input_writer.send(input_frame.tobytes())
            target_writer.send(target_frame.tobytes())
            frame_count += 1
    finally:
        if input_writer is not None:
            input_writer.close()
        if target_writer is not None:
            target_writer.close()
    if frame_count == 0:
        raise ValueError("Cannot encode an empty scene")
    return frame_count, width, height


def validate_round_trip(path: Path, source_frames: list[bytes], role: str) -> float:
    """Verify decoded H.264 preserves source order/count/geometry within a fixed quality floor."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot decode {role} video: {path}")
    psnr_values: list[float] = []
    try:
        for index, raw in enumerate(source_frames):
            ok, decoded_bgr = capture.read()
            if not ok:
                raise ValueError(f"{role} video ended before frame {index}")
            source_rgb = decode_png(raw, f"{role} source frame {index}")
            decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
            if decoded_rgb.shape != source_rgb.shape:
                raise ValueError(f"{role} decoded geometry mismatch at frame {index}")
            mse = float(np.mean((decoded_rgb.astype(np.float32) - source_rgb.astype(np.float32)) ** 2))
            psnr = float("inf") if mse == 0 else 10.0 * np.log10((255.0 ** 2) / mse)
            psnr_values.append(float(psnr))
        if capture.read()[0]:
            raise ValueError(f"{role} video contains more than {len(source_frames)} frames")
    finally:
        capture.release()
    minimum = min(psnr_values)
    if minimum < MIN_ROUND_TRIP_PSNR_DB:
        raise ValueError(
            f"{role} H.264 round-trip PSNR {minimum:.2f} dB is below "
            f"{MIN_ROUND_TRIP_PSNR_DB:.2f} dB"
        )
    return minimum
