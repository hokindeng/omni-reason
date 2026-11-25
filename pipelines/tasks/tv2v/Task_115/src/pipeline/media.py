from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image

from .config import (
    FPS,
    FRAME_COUNT,
    INPUT_CRF,
    MAX_TARGET_INTERIOR_CHANNEL_ERROR,
    MIN_INPUT_RGB_PSNR_DB,
    TARGET_CRF,
)
from .palette import RENDER_PALETTE, colorize
from .source import FramePair


@dataclass(frozen=True)
class MediaAudit:
    source_width: int
    source_height: int
    width: int
    height: int
    pad_right: int
    pad_bottom: int
    frame_count: int
    label_values: tuple[int, ...]
    semantic_class_count: int
    void_pixel_fraction: float
    input_rgb_psnr_db: float
    target_interior_max_channel_error: int
    boundary_pixel_fraction: float

    def as_dict(self) -> dict[str, object]:
        return {
            "source_width": self.source_width,
            "source_height": self.source_height,
            "width": self.width,
            "height": self.height,
            "pad_right": self.pad_right,
            "pad_bottom": self.pad_bottom,
            "frame_count": self.frame_count,
            "label_values": list(self.label_values),
            "semantic_class_count": self.semantic_class_count,
            "void_pixel_fraction": self.void_pixel_fraction,
            "input_rgb_psnr_db": self.input_rgb_psnr_db,
            "target_interior_max_channel_error": self.target_interior_max_channel_error,
            "boundary_pixel_fraction": self.boundary_pixel_fraction,
        }


def _ffmpeg_command(
    ffmpeg: str,
    destination: Path,
    *,
    width: int,
    height: int,
    crf: int,
) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{width}x{height}",
        "-r",
        str(int(FPS)),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        str(crf),
        "-preset",
        "medium",
        "-threads",
        "2",
        "-movflags",
        "+faststart",
        str(destination),
    ]


def _encode_arrays(
    arrays: Iterable[np.ndarray],
    destination: Path,
    *,
    width: int,
    height: int,
    crf: int,
    ffmpeg: str,
) -> None:
    process = subprocess.Popen(
        _ffmpeg_command(
            ffmpeg,
            destination,
            width=width,
            height=height,
            crf=crf,
        ),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None and process.stderr is not None
    try:
        for frame in arrays:
            if frame.shape != (height, width, 3) or frame.dtype != np.uint8:
                raise ValueError(f"Invalid RGB frame for encoding: {frame.shape} {frame.dtype}")
            process.stdin.write(np.ascontiguousarray(frame).tobytes())
        process.stdin.close()
        error = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except BrokenPipeError as error:
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        diagnostic = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
        raise RuntimeError(
            f"ffmpeg pipe failed for {destination} (exit {return_code}): "
            f"{diagnostic.strip()}"
        ) from error
    except BaseException:
        process.kill()
        process.wait()
        raise
    finally:
        for stream in (process.stdin, process.stderr):
            if not stream.closed:
                try:
                    stream.close()
                except BrokenPipeError:
                    pass
    if return_code != 0:
        raise RuntimeError(f"ffmpeg failed for {destination}: {error.strip()}")


def _probe(path: Path, ffprobe: str) -> dict[str, object]:
    completed = subprocess.run(
        [
            ffprobe,
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            "stream=codec_type,codec_name,profile,pix_fmt,width,height,avg_frame_rate,nb_read_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1 or streams[0].get("codec_type") != "video":
        raise ValueError(f"Expected one video stream and no audio: {path}")
    stream = streams[0]
    numerator, denominator = str(stream["avg_frame_rate"]).split("/", 1)
    fps = float(numerator) / float(denominator)
    observed = {
        "codec": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "pix_fmt": stream.get("pix_fmt"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "fps": fps,
        "frame_count": int(stream.get("nb_read_frames", 0)),
    }
    if (
        observed["codec"] != "h264"
        or observed["profile"] != "High"
        or observed["pix_fmt"] != "yuv420p"
        or abs(fps - FPS) > 0.001
        or observed["frame_count"] != FRAME_COUNT
    ):
        raise ValueError(f"Encoded media contract mismatch for {path}: {observed}")
    return observed


def _decode(path: Path, ffmpeg: str, *, width: int, height: int) -> np.ndarray:
    completed = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-",
        ],
        check=True,
        capture_output=True,
    )
    expected = FRAME_COUNT * height * width * 3
    if len(completed.stdout) != expected:
        raise ValueError(
            f"Decoded byte count mismatch for {path}: {len(completed.stdout)} != {expected}"
        )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        FRAME_COUNT, height, width, 3
    )


def _dilated_boundaries(labels: np.ndarray, iterations: int = 2) -> np.ndarray:
    boundary = np.zeros(labels.shape, dtype=bool)
    boundary[:, 1:, :] |= labels[:, 1:, :] != labels[:, :-1, :]
    boundary[:, :-1, :] |= labels[:, :-1, :] != labels[:, 1:, :]
    boundary[:, :, 1:] |= labels[:, :, 1:] != labels[:, :, :-1]
    boundary[:, :, :-1] |= labels[:, :, :-1] != labels[:, :, 1:]
    for _ in range(iterations):
        expanded = boundary.copy()
        expanded[:, 1:, :] |= boundary[:, :-1, :]
        expanded[:, :-1, :] |= boundary[:, 1:, :]
        expanded[:, :, 1:] |= boundary[:, :, :-1]
        expanded[:, :, :-1] |= boundary[:, :, 1:]
        boundary = expanded
    return boundary


def encode_and_audit_pair(
    frames: tuple[FramePair, ...],
    input_path: Path,
    target_path: Path,
    *,
    ffmpeg: str,
    ffprobe: str,
) -> MediaAudit:
    if len(frames) != FRAME_COUNT:
        raise ValueError(f"Expected {FRAME_COUNT} frame pairs, got {len(frames)}")
    input_arrays: list[np.ndarray] = []
    labels_by_frame: list[np.ndarray] = []
    geometry: tuple[int, int] | None = None
    for pair in frames:
        with Image.open(pair.input_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        with Image.open(pair.mask_path) as image:
            labels = np.asarray(image, dtype=np.uint8)
        if labels.ndim != 2:
            raise ValueError(f"Mask is not indexed single-channel: {pair.mask_path}")
        if rgb.shape[:2] != labels.shape:
            raise ValueError(f"RGB/mask geometry mismatch for frame {pair.stem}")
        current_geometry = (rgb.shape[1], rgb.shape[0])
        if geometry is None:
            geometry = current_geometry
        elif geometry != current_geometry:
            raise ValueError(f"Geometry changes within selected window: {pair.stem}")
        colorize(labels)
        input_arrays.append(rgb.copy())
        labels_by_frame.append(labels.copy())
    assert geometry is not None
    source_width, source_height = geometry
    pad_right = source_width % 2
    pad_bottom = source_height % 2
    if pad_right or pad_bottom:
        input_arrays = [
            np.pad(
                frame,
                ((0, pad_bottom), (0, pad_right), (0, 0)),
                mode="edge",
            )
            for frame in input_arrays
        ]
        labels_by_frame = [
            np.pad(
                labels,
                ((0, pad_bottom), (0, pad_right)),
                mode="edge",
            )
            for labels in labels_by_frame
        ]
    width = source_width + pad_right
    height = source_height + pad_bottom
    labels_stack = np.stack(labels_by_frame)
    target_arrays = RENDER_PALETTE[labels_stack]
    _encode_arrays(
        input_arrays,
        input_path,
        width=width,
        height=height,
        crf=INPUT_CRF,
        ffmpeg=ffmpeg,
    )
    _encode_arrays(
        target_arrays,
        target_path,
        width=width,
        height=height,
        crf=TARGET_CRF,
        ffmpeg=ffmpeg,
    )
    input_probe = _probe(input_path, ffprobe)
    target_probe = _probe(target_path, ffprobe)
    output_geometry = (width, height)
    if (input_probe["width"], input_probe["height"]) != output_geometry:
        raise ValueError(f"Input geometry changed during encoding: {input_probe}")
    if (target_probe["width"], target_probe["height"]) != output_geometry:
        raise ValueError(f"Target geometry changed during encoding: {target_probe}")
    decoded_input = _decode(input_path, ffmpeg, width=width, height=height)
    decoded_target = _decode(target_path, ffmpeg, width=width, height=height)
    source_input = np.stack(input_arrays)
    difference = decoded_input.astype(np.float64) - source_input.astype(np.float64)
    mse = float(np.mean(difference * difference))
    input_psnr = float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
    if input_psnr < MIN_INPUT_RGB_PSNR_DB:
        raise ValueError(
            "Input round-trip PSNR is too low: "
            f"{input_psnr:.3f} dB < {MIN_INPUT_RGB_PSNR_DB:.1f} dB"
        )
    boundary = _dilated_boundaries(labels_stack)
    interior = ~boundary
    target_error = np.abs(
        decoded_target.astype(np.int16) - target_arrays.astype(np.int16)
    )
    interior_max = int(target_error[interior].max()) if np.any(interior) else 0
    if interior_max > MAX_TARGET_INTERIOR_CHANNEL_ERROR:
        raise ValueError(
            f"Target interior palette error is too high: {interior_max} levels"
        )
    values = tuple(int(value) for value in np.unique(labels_stack))
    semantic_values = tuple(value for value in values if value not in {0, 255})
    void_pixels = int(np.count_nonzero((labels_stack == 0) | (labels_stack == 255)))
    return MediaAudit(
        source_width=source_width,
        source_height=source_height,
        width=width,
        height=height,
        pad_right=pad_right,
        pad_bottom=pad_bottom,
        frame_count=FRAME_COUNT,
        label_values=values,
        semantic_class_count=len(semantic_values),
        void_pixel_fraction=void_pixels / labels_stack.size,
        input_rgb_psnr_db=input_psnr,
        target_interior_max_channel_error=interior_max,
        boundary_pixel_fraction=float(np.mean(boundary)),
    )
