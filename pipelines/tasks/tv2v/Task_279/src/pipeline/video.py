"""HDF5 RGB decoding, fixed multiview mosaics, encoding, and full probes."""

from __future__ import annotations

import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import h5py
import imageio_ffmpeg
import numpy as np


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: float
    num_frames: int
    codec_name: str
    pixel_format: str
    video_streams: int
    audio_streams: int

    def media_dict(self, filename: str) -> dict[str, int | float | str]:
        return {
            "file": filename,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _decode_rgb(payload: object, *, context: str) -> np.ndarray:
    encoded = np.asarray(payload, dtype=np.uint8).reshape(-1)
    if encoded.size == 0:
        raise ValueError(f"empty encoded RGB payload: {context}")
    bgr = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError(f"failed to decode RGB payload: {context}")
    if bgr.shape != (480, 640, 3):
        raise ValueError(f"unexpected RGB shape {bgr.shape}: {context}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def iter_mosaic_frames(
    handle: h5py.File,
    raw_indices: Iterable[int],
    *,
    ordered_views: tuple[str, ...],
) -> Iterable[np.ndarray]:
    streams = {
        view: handle[f"camera_observations/color_images/{view}"]
        for view in ordered_views
    }
    for raw_index in raw_indices:
        tiles = [
            _decode_rgb(
                streams[view][raw_index],
                context=f"{view}[{raw_index}]",
            )
            for view in ordered_views
        ]
        yield np.concatenate(tiles, axis=1)


def audit_source_payload_changes(
    handle: h5py.File,
    raw_indices: list[int],
    *,
    ordered_views: tuple[str, ...],
) -> dict[str, dict[str, int]]:
    """Reject frozen, severely stalled, or badly imbalanced source views."""

    if len(raw_indices) < 2:
        raise ValueError("source cadence audit requires at least two raw frames")
    result: dict[str, dict[str, int]] = {}
    for view in ordered_views:
        stream = handle[f"camera_observations/color_images/{view}"]
        previous: bytes | None = None
        changes = 0
        current_run = 0
        maximum_identical_run = 0
        unique_payloads: set[bytes] = set()
        for raw_index in raw_indices:
            payload = bytes(stream[raw_index])
            unique_payloads.add(payload)
            if previous is None or payload != previous:
                if previous is not None:
                    changes += 1
                current_run = 1
            else:
                current_run += 1
            maximum_identical_run = max(maximum_identical_run, current_run)
            previous = payload
        if changes == 0:
            raise ValueError(f"source view is completely frozen: {view}")
        change_fraction = changes / (len(raw_indices) - 1)
        if change_fraction < 0.5:
            raise ValueError(f"source view update rate is too low: {view}")
        if maximum_identical_run > 15:
            raise ValueError(f"source view has a prolonged static run: {view}")
        result[view] = {
            "raw_frame_count": len(raw_indices),
            "payload_change_count": changes,
            "unique_payload_count": len(unique_payloads),
            "maximum_identical_run_frames": maximum_identical_run,
        }
    observed_changes = [item["payload_change_count"] for item in result.values()]
    if min(observed_changes) / max(observed_changes) < 0.7:
        raise ValueError("source view update rates are materially imbalanced")
    return result


def compare_video_to_source(
    handle: h5py.File,
    raw_indices: list[int],
    video_path: str | Path,
    *,
    ordered_views: tuple[str, ...],
    minimum_psnr_db: float = 35.0,
) -> dict[str, float | int | bool]:
    """Prove decoded output frames match the declared lossy-encoded mosaics."""
    capture = cv2.VideoCapture(str(Path(video_path)), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise ValueError(f"could not open output for source comparison: {video_path}")
    psnr_values: list[float] = []
    decoded_count = 0
    try:
        for expected_rgb in iter_mosaic_frames(
            handle,
            raw_indices,
            ordered_views=ordered_views,
        ):
            ok, observed_bgr = capture.read()
            if not ok or observed_bgr is None:
                raise ValueError("output ended before the declared source selection")
            observed_rgb = cv2.cvtColor(observed_bgr, cv2.COLOR_BGR2RGB)
            if observed_rgb.shape != expected_rgb.shape:
                raise ValueError("output mosaic geometry differs from source mosaic")
            difference = observed_rgb.astype(np.float64) - expected_rgb.astype(np.float64)
            mse = float(np.mean(difference * difference))
            psnr = float("inf") if mse == 0 else float(10.0 * np.log10((255.0**2) / mse))
            psnr_values.append(psnr)
            decoded_count += 1
        extra_ok, _ = capture.read()
        if extra_ok:
            raise ValueError("output contains frames beyond the declared source selection")
    finally:
        capture.release()
    if decoded_count != len(raw_indices) or not psnr_values:
        raise ValueError("source comparison frame count mismatch")
    finite_psnr = [value for value in psnr_values if np.isfinite(value)]
    minimum = min(finite_psnr) if finite_psnr else float("inf")
    mean = float(np.mean(finite_psnr)) if finite_psnr else float("inf")
    if minimum < minimum_psnr_db:
        raise ValueError(
            f"output frame differs from declared HDF5 mosaic: {minimum:.3f} dB"
        )
    return {
        "frame_count": decoded_count,
        "minimum_psnr_db": round(minimum, 6) if np.isfinite(minimum) else 999.0,
        "mean_psnr_db": round(mean, 6) if np.isfinite(mean) else 999.0,
        "threshold_psnr_db": minimum_psnr_db,
        "valid": True,
    }


def encode_mosaic(
    handle: h5py.File,
    raw_indices: list[int],
    destination: str | Path,
    *,
    ordered_views: tuple[str, ...],
    fps: float,
    crf: int = 18,
) -> VideoProbe:
    if not raw_indices:
        raise ValueError("refusing to encode an empty frame selection")
    output = Path(destination)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if isinstance(crf, bool) or not isinstance(crf, int) or not 0 <= crf <= 51:
        raise ValueError("CRF must be an integer between 0 and 51")
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (640 * len(ordered_views), 480),
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        fps=fps,
        codec="libx264",
        macro_block_size=1,
        ffmpeg_log_level="error",
        output_params=[
            "-preset",
            "medium",
            "-crf",
            str(crf),
            "-threads",
            "1",
            "-an",
            "-sn",
            "-dn",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in iter_mosaic_frames(
            handle,
            raw_indices,
            ordered_views=ordered_views,
        ):
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()
    probe = probe_video(output)
    if probe.num_frames != len(raw_indices):
        raise ValueError("encoded frame count differs from source selection")
    return probe


def _ffmpeg_description(path: Path) -> str:
    result = subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-i",
            str(path),
            "-f",
            "null",
            "-",
        ],
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise ValueError(f"ffmpeg full decode failed for {path.name}")
    return result.stderr


def ffmpeg_binary() -> str:
    """Return the pinned imageio-ffmpeg executable used by this pipeline."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def probe_video(path: str | Path) -> VideoProbe:
    source = Path(path)
    if not source.is_file() or source.is_symlink() or source.stat().st_size <= 0:
        raise ValueError(f"video is missing, empty, or a symlink: {source}")
    capture = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    if not capture.isOpened():
        raise ValueError(f"OpenCV could not open {source}")
    width = int(round(capture.get(cv2.CAP_PROP_FRAME_WIDTH)))
    height = int(round(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    reported = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
    decoded = 0
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        if frame is None or frame.shape != (height, width, 3):
            capture.release()
            raise ValueError(f"decoded video geometry changed in {source}")
        decoded += 1
    capture.release()
    if min(width, height, fps, decoded) <= 0 or decoded != reported:
        raise ValueError(f"video probe/frame-count mismatch for {source}")

    description = _ffmpeg_description(source)
    input_description = description.split("Stream mapping:", 1)[0]
    video_lines = [line for line in input_description.splitlines() if "Video:" in line]
    audio_lines = [line for line in input_description.splitlines() if "Audio:" in line]
    if len(video_lines) != 1:
        raise ValueError("output must contain exactly one video stream")
    video_line = video_lines[0].lower()
    codec_name = "h264" if re.search(r"video:\s*h264\b", video_line) else "unknown"
    pixel_format = "yuv420p" if re.search(r"\byuv420p(?:\b|\()", video_line) else "unknown"
    return VideoProbe(
        width=width,
        height=height,
        fps=round(fps, 6),
        num_frames=decoded,
        codec_name=codec_name,
        pixel_format=pixel_format,
        video_streams=len(video_lines),
        audio_streams=len(audio_lines),
    )
