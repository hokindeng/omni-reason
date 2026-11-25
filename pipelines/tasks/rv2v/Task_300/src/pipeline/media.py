"""Official-timing RGB extraction, Task 300 rendering, and lossless encoding."""

from __future__ import annotations

import io
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageChops

from .candidates import frame_number
from .config import (
    CODEC_SUPPORT_DILATION_PIXELS,
    ENCODER_CODEC,
    ENCODER_PIXEL_FORMAT,
    ENCODER_PRESET,
    ENCODER_QUANTIZER,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    nominal_fps,
)
from .render import RenderedFrame, render_frame


def _run(command: list[str]) -> None:
    result = subprocess.run(command, check=False, capture_output=True, text=True)
    if result.returncode != 0:
        message = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(f"media command failed ({result.returncode}): {message}")


def _sparse_anchor(
    archive: zipfile.ZipFile, video_id: str, number: int
) -> Image.Image:
    name = f"{video_id}_frame_{number:010d}.jpg"
    matches = [item for item in archive.infolist() if Path(item.filename).name == name]
    if len(matches) != 1:
        raise ValueError(f"expected one sparse RGB anchor {name}, found {len(matches)}")
    with Image.open(io.BytesIO(archive.read(matches[0]))) as decoded:
        return decoded.convert("RGB").resize(
            (FRAME_WIDTH, FRAME_HEIGHT), Image.Resampling.BILINEAR
        )


def extract_window(
    source_video: Path,
    sparse_rgb: Path,
    video_id: str,
    start_frame: int,
    end_frame: int,
    destination: Path,
) -> list[Path]:
    if start_frame <= 0 or end_frame < start_frame:
        raise ValueError("invalid VISOR frame interval")
    destination.mkdir(parents=True, exist_ok=False)
    fps = nominal_fps(video_id)
    frame_count = end_frame - start_frame + 1
    start_seconds = (start_frame - 1) / fps
    pattern = destination / "frame_%06d.png"
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-ss",
            f"{start_seconds:.12f}",
            "-i",
            str(source_video),
            "-vf",
            f"scale={FRAME_WIDTH}:{FRAME_HEIGHT}:flags=bilinear",
            "-frames:v",
            str(frame_count),
            "-start_number",
            "0",
            str(pattern),
        ]
    )
    frames = sorted(destination.glob("frame_*.png"))
    if [path.name for path in frames] != [
        f"frame_{index:06d}.png" for index in range(frame_count)
    ]:
        raise ValueError("RGB extraction did not produce the complete ordered interval")
    with zipfile.ZipFile(sparse_rgb) as archive:
        anchors = {
            0: _sparse_anchor(archive, video_id, start_frame),
            frame_count - 1: _sparse_anchor(archive, video_id, end_frame),
        }
    for index, image in anchors.items():
        image.save(frames[index], format="PNG", compress_level=6)
    return frames


def render_target_frames(
    rgb_frames: list[Path],
    dense_frames: list[dict[str, Any]],
    video_id: str,
    start_frame: int,
    destination: Path,
) -> tuple[list[Path], list[Image.Image], dict[str, int]]:
    destination.mkdir(parents=True, exist_ok=False)
    by_number: dict[int, dict[str, Any]] = {}
    for frame in dense_frames:
        image = frame.get("image")
        if not isinstance(image, dict):
            raise ValueError("invalid dense image record")
        number = frame_number(image.get("name"), video_id)
        if number in by_number:
            raise ValueError(f"duplicate dense frame: {video_id}/{number}")
        by_number[number] = frame

    target_paths: list[Path] = []
    supports: list[Image.Image] = []
    counts = {
        "mask_pixels": 0,
        "labels": 0,
        "changed_support_pixels": 0,
        "min_annotation_mask_pixels": FRAME_WIDTH * FRAME_HEIGHT,
        "max_annotation_mask_pixels": 0,
    }
    for offset, source_path in enumerate(rgb_frames):
        number = start_frame + offset
        if number not in by_number:
            raise ValueError(f"missing dense annotation frame: {video_id}/{number}")
        with Image.open(source_path) as decoded:
            source = decoded.convert("RGB")
        rendered: RenderedFrame = render_frame(
            source, by_number[number].get("annotations")
        )
        difference = ImageChops.difference(source, rendered.image).convert("L")
        outside = ImageChops.multiply(
            difference,
            rendered.changed_support.point(lambda value: 0 if value else 255),
        )
        if outside.getbbox() is not None:
            raise ValueError(f"renderer changed a pixel outside declared support: {number}")
        target = destination / f"frame_{offset:06d}.png"
        rendered.image.save(target, format="PNG", compress_level=6)
        target_paths.append(target)
        supports.append(rendered.changed_support)
        counts["mask_pixels"] += rendered.mask_pixel_count
        counts["labels"] += len(rendered.labels)
        counts["min_annotation_mask_pixels"] = min(
            counts["min_annotation_mask_pixels"],
            rendered.min_annotation_mask_pixels,
        )
        counts["max_annotation_mask_pixels"] = max(
            counts["max_annotation_mask_pixels"],
            rendered.max_annotation_mask_pixels,
        )
        counts["changed_support_pixels"] += sum(
            value * frequency
            for value, frequency in enumerate(rendered.changed_support.histogram())
        ) // 255
    if set(by_number) != set(range(start_frame, start_frame + len(rgb_frames))):
        raise ValueError("dense annotation interval does not equal the extracted RGB interval")
    return target_paths, supports, counts


def encode(frames: list[Path], output: Path, fps: int) -> None:
    if not frames or [path.name for path in frames] != [
        f"frame_{index:06d}.png" for index in range(len(frames))
    ]:
        raise ValueError("frame sequence must be continuous from zero")
    _run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(frames[0].parent / "frame_%06d.png"),
            "-an",
            "-threads",
            "1",
            "-c:v",
            ENCODER_CODEC,
            "-preset",
            ENCODER_PRESET,
            "-qp",
            str(ENCODER_QUANTIZER),
            "-pix_fmt",
            ENCODER_PIXEL_FORMAT,
            "-colorspace",
            "bt709",
            "-color_primaries",
            "bt709",
            "-color_trc",
            "bt709",
            "-color_range",
            "tv",
            "-movflags",
            "+faststart",
            "-frames:v",
            str(len(frames)),
            str(output),
        ]
    )


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode video: {path}")
    metadata = {
        "width": int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH))),
        "height": int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT))),
    }
    capture.release()
    return metadata


def verify_encoded_pair(
    input_video: Path, target_video: Path, supports: list[Image.Image]
) -> dict[str, int]:
    input_capture = cv2.VideoCapture(str(input_video))
    target_capture = cv2.VideoCapture(str(target_video))
    if not input_capture.isOpened() or not target_capture.isOpened():
        raise ValueError("cannot decode encoded Input/Target pair")
    frame_index = 0
    outside_max = 0
    changed_inside = 0
    while True:
        input_ok, input_frame = input_capture.read()
        target_ok, target_frame = target_capture.read()
        if input_ok != target_ok:
            raise ValueError("encoded Input/Target length mismatch")
        if not input_ok:
            break
        if frame_index >= len(supports) or input_frame.shape != target_frame.shape:
            raise ValueError("encoded Input/Target geometry mismatch")
        support = np.asarray(supports[frame_index], dtype=np.uint8).astype(bool)
        if ENCODER_PIXEL_FORMAT == "yuv420p":
            kernel_size = 2 * CODEC_SUPPORT_DILATION_PIXELS + 1
            support = cv2.dilate(
                support.astype(np.uint8),
                np.ones((kernel_size, kernel_size), dtype=np.uint8),
            ).astype(bool)
            support = support.reshape(
                FRAME_HEIGHT // 2, 2, FRAME_WIDTH // 2, 2
            ).any(axis=(1, 3)).repeat(2, axis=0).repeat(2, axis=1)
        delta = np.abs(input_frame.astype(np.int16) - target_frame.astype(np.int16))
        outside = ~support
        if np.any(outside):
            outside_max = max(outside_max, int(delta[outside].max()))
        if np.any(support):
            changed_inside += int(np.count_nonzero(np.any(delta[support] != 0, axis=1)))
        frame_index += 1
    input_capture.release()
    target_capture.release()
    if frame_index != len(supports):
        raise ValueError(f"decoded {frame_index} frames, expected {len(supports)}")
    if outside_max != 0:
        raise ValueError(f"decoded pixels changed outside render support: {outside_max}")
    if changed_inside == 0:
        raise ValueError("non-empty render support produced no decoded target change")
    return {
        "codec_support_exterior_max_channel_delta": outside_max,
        "changed_codec_support_pixels": changed_inside,
    }
