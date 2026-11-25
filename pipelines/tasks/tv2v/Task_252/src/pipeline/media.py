"""Deterministic native-resolution paired video rendering."""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .annotations import render_annotations
from .config import (
    FPS,
    VIDEO_CODEC,
    VIDEO_CRF,
    VIDEO_PIXEL_FORMAT,
    VIDEO_PRESET,
    VIDEO_THREADS,
)
from .waymo_reader import SceneAnalysis, front_image_bytes, iter_waymo_frames


class RawVideoEncoder:
    def __init__(self, path: Path, width: int, height: int) -> None:
        self.path = path
        self.width = width
        self.height = height
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{width}x{height}",
            "-r",
            f"{FPS:.12g}",
            "-i",
            "-",
            "-an",
            "-c:v",
            VIDEO_CODEC,
            "-preset",
            VIDEO_PRESET,
            "-crf",
            str(VIDEO_CRF),
            "-pix_fmt",
            VIDEO_PIXEL_FORMAT,
            "-threads",
            str(VIDEO_THREADS),
            "-map_metadata",
            "-1",
            "-metadata",
            "creation_time=1970-01-01T00:00:00Z",
            "-movflags",
            "+faststart",
            "-y",
            str(path),
        ]
        self.process = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
        )

    def write(self, frame: np.ndarray) -> None:
        if frame.shape != (self.height, self.width, 3) or frame.dtype != np.uint8:
            raise ValueError("encoder frame shape or type mismatch")
        if self.process.stdin is None:
            raise RuntimeError("encoder stdin is unavailable")
        self.process.stdin.write(frame.tobytes())

    def close(self) -> None:
        if self.process.stdin is None or self.process.stderr is None:
            raise RuntimeError("encoder pipes are unavailable")
        self.process.stdin.close()
        return_code = self.process.wait()
        stderr = self.process.stderr.read().decode("utf-8", errors="replace")
        self.process.stderr.close()
        if return_code != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}: {stderr.strip()}")
        if not self.path.is_file() or self.path.stat().st_size <= 0:
            raise RuntimeError(f"ffmpeg did not create a valid file: {self.path}")

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.kill()
            self.process.wait()


def decode_front_rgb(frame: Any, expected_size: tuple[int, int]) -> np.ndarray:
    with Image.open(io.BytesIO(front_image_bytes(frame))) as image:
        rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
    width, height = expected_size
    if rgb.shape != (height, width, 3):
        raise ValueError("decoded FRONT image differs from official calibration dimensions")
    return rgb


def render_scene_pair(
    tfrecord_path: Path,
    analysis: SceneAnalysis,
    input_path: Path,
    target_path: Path,
) -> dict[str, Any]:
    input_encoder = RawVideoEncoder(input_path, analysis.width, analysis.height)
    target_encoder = (
        RawVideoEncoder(target_path, analysis.width, analysis.height)
        if analysis.annotated_vehicle_frames > 0
        else None
    )
    mask_digest = hashlib.sha256()
    overlay_pixels = 0
    observed_frames = 0
    try:
        for frame_index, frame in enumerate(iter_waymo_frames(tfrecord_path)):
            if frame_index >= analysis.frame_count:
                raise ValueError("second pass has more frames than source analysis")
            input_rgb = decode_front_rgb(frame, (analysis.width, analysis.height))
            target_rgb, mask = render_annotations(
                input_rgb, analysis.annotations_by_frame[frame_index]
            )
            if not np.array_equal(input_rgb[~mask], target_rgb[~mask]):
                raise ValueError("target changes source pixels outside the overlay mask")
            if analysis.annotations_by_frame[frame_index] and not np.any(mask):
                raise ValueError("annotated frame has an empty overlay mask")
            mask_digest.update(mask.tobytes())
            overlay_pixels += int(mask.sum())
            input_encoder.write(input_rgb)
            if target_encoder is not None:
                target_encoder.write(target_rgb)
            observed_frames += 1
        if observed_frames != analysis.frame_count:
            raise ValueError("second pass frame count differs from source analysis")
        input_encoder.close()
        if target_encoder is not None:
            target_encoder.close()
        else:
            shutil.copyfile(input_path, target_path)
    except Exception:
        input_encoder.abort()
        if target_encoder is not None:
            target_encoder.abort()
        raise
    return {
        "frame_count": observed_frames,
        "overlay_mask_sha256": mask_digest.hexdigest(),
        "overlay_pixels": overlay_pixels,
        "preencode_background_identity": True,
    }
