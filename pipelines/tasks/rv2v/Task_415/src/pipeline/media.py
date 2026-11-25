"""Bounded source decode, deterministic rendering, encoding, and probing."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image

from .contract import FRAME_COUNT, depth_valid_mask


CANVAS_WIDTH = 640
CANVAS_HEIGHT = 360
CANVAS_SIZE = (CANVAS_WIDTH, CANVAS_HEIGHT)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resize_rgb(frame: np.ndarray) -> np.ndarray:
    value = np.asarray(frame)
    if value.dtype != np.uint8 or value.ndim != 3 or value.shape[2] != 3:
        raise TypeError(f"RGB render must be uint8 HxWx3, got {value.dtype} {value.shape}")
    return cv2.resize(value, CANVAS_SIZE, interpolation=cv2.INTER_AREA)


def _capture(path: Path, *, depth: bool) -> cv2.VideoCapture:
    if depth:
        capture = cv2.VideoCapture(
            str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_CONVERT_RGB, 0]
        )
    else:
        capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open publisher video: {path}")
    return capture


def _normalize_decoded_depth(frame: np.ndarray, path: Path) -> np.ndarray:
    value = np.asarray(frame)
    if value.ndim == 3 and value.shape[2] == 1:
        value = value[:, :, 0]
    if value.dtype != np.uint16 or value.ndim != 2:
        raise TypeError(
            f"publisher DEPTH must decode as uint16 plane: {path}: {value.dtype} {value.shape}"
        )
    return value


def scan_depth_invalid_ratios(path: str | Path) -> np.ndarray:
    source = Path(path)
    result: list[float] = []
    capture = _capture(source, depth=True)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            depth = _normalize_decoded_depth(frame, source)
            result.append(float((~depth_valid_mask(depth)).mean()))
    finally:
        capture.release()
    if not result:
        raise RuntimeError(f"publisher DEPTH decoded zero frames: {source}")
    return np.asarray(result, dtype=np.float64)


def scan_rgb_motion_scores(path: str | Path) -> np.ndarray:
    source = Path(path)
    result: list[float] = []
    previous: np.ndarray | None = None
    capture = _capture(source, depth=False)
    try:
        while True:
            ok, bgr = capture.read()
            if not ok:
                break
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA)
            score = 0.0 if previous is None else float(
                np.mean(np.abs(gray.astype(np.int16) - previous.astype(np.int16)))
            )
            result.append(score)
            previous = gray
    finally:
        capture.release()
    if not result:
        raise RuntimeError(f"publisher DRGB decoded zero frames: {source}")
    return np.asarray(result, dtype=np.float64)


def decode_video_indices(
    path: str | Path,
    indices: Iterable[int],
    *,
    depth: bool,
) -> list[np.ndarray]:
    source = Path(path)
    wanted = [int(item) for item in indices]
    if len(wanted) != FRAME_COUNT or len(set(wanted)) != FRAME_COUNT:
        raise ValueError(f"requested source indices must be {FRAME_COUNT} unique frames")
    if wanted != sorted(wanted):
        raise ValueError("requested source indices must be increasing")
    capture = _capture(source, depth=depth)
    decoded: dict[int, np.ndarray] = {}
    try:
        if not capture.set(cv2.CAP_PROP_POS_FRAMES, wanted[0]):
            raise RuntimeError(f"cannot seek {source} to source frame {wanted[0]}")
        wanted_set = set(wanted)
        for source_index in range(wanted[0], wanted[-1] + 1):
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError(f"cannot decode {source} frame {source_index}")
            if source_index not in wanted_set:
                continue
            if depth:
                decoded[source_index] = _normalize_decoded_depth(frame, source).copy()
            else:
                decoded[source_index] = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    finally:
        capture.release()
    if set(decoded) != wanted_set:
        raise RuntimeError(f"publisher video/frame bijection failed for {source}")
    return [decoded[item] for item in wanted]


def ffprobe_video(path: str | Path, ffprobe: str | Path = "ffprobe") -> dict[str, object]:
    completed = subprocess.run(
        [
            str(ffprobe), "-v", "error", "-count_frames", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_read_frames",
            "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"expected one video stream: {path}")
    return streams[0]


def ffprobe_frame_timestamps_us(
    path: str | Path,
    ffprobe: str | Path = "ffprobe",
) -> list[int]:
    completed = subprocess.run(
        [
            str(ffprobe), "-v", "error", "-select_streams", "v:0",
            "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    frames = json.loads(completed.stdout).get("frames", [])
    result = []
    for frame in frames:
        value = frame.get("best_effort_timestamp_time")
        if value is None:
            raise RuntimeError(f"encoded frame lacks a timestamp: {path}")
        result.append(int((Decimal(value) * 1_000_000).quantize(Decimal("1"), rounding=ROUND_HALF_UP)))
    return result


def _ffprobe_sibling(ffmpeg: str | Path) -> str | Path:
    path = Path(ffmpeg)
    if path.name != "ffmpeg" or path.parent == Path("."):
        return "ffprobe"
    sibling = path.with_name("ffprobe")
    return sibling if sibling.is_file() else "ffprobe"


def encode_timestamped_frames(
    frames: Sequence[np.ndarray],
    timestamps_us: Sequence[int],
    destination: str | Path,
    *,
    ffmpeg: str | Path = "ffmpeg",
    ffprobe: str | Path | None = None,
) -> dict[str, object]:
    """Encode 81 frames with publisher-relative variable PTS in a deterministic MP4."""
    if len(frames) != FRAME_COUNT or len(timestamps_us) != FRAME_COUNT:
        raise ValueError("canonical video requires exactly 81 frames and timestamps")
    timestamps = np.asarray(timestamps_us, dtype=np.int64)
    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("video timestamps must be strictly increasing")
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"create-only media collision: {destination}")
    expected_relative_us = [int(item - timestamps[0]) for item in timestamps]
    setpts_expression = "+".join(
        f"eq(N\\,{index})*{timestamp_us}"
        for index, timestamp_us in enumerate(expected_relative_us)
    )
    timestamp_filter = f"settb=expr=1/1000000,setpts={setpts_expression}"
    with tempfile.TemporaryDirectory(prefix="eventkitchen-vfr-") as temporary_text:
        temporary = Path(temporary_text)
        for index, frame in enumerate(frames):
            value = np.asarray(frame)
            if value.dtype != np.uint8 or value.shape != (CANVAS_HEIGHT, CANVAS_WIDTH, 3):
                raise TypeError(f"bad canonical frame {index}: {value.dtype} {value.shape}")
            Image.fromarray(value, mode="RGB").save(
                temporary / f"{index:06d}.png", optimize=False, compress_level=6
            )
        subprocess.run(
            [
                str(ffmpeg), "-hide_banner", "-loglevel", "error", "-framerate", "1",
                "-start_number", "0", "-i", str(temporary / "%06d.png"),
                "-frames:v", str(FRAME_COUNT), "-vf", timestamp_filter,
                "-fps_mode", "passthrough", "-enc_time_base", "1:1000000",
                "-c:v", "libx264", "-preset", "medium", "-crf", "18", "-pix_fmt", "yuv420p",
                "-threads", "1", "-map_metadata", "-1", "-video_track_timescale", "1000000",
                "-movflags", "+faststart", str(destination),
            ],
            check=True,
        )
    ffprobe_executable = ffprobe if ffprobe is not None else _ffprobe_sibling(ffmpeg)
    probe = ffprobe_video(destination, ffprobe_executable)
    if int(probe["nb_read_frames"]) != FRAME_COUNT:
        raise RuntimeError(f"encoded media does not decode to 81 frames: {destination}")
    encoded_timestamps_us = ffprobe_frame_timestamps_us(destination, ffprobe_executable)
    if encoded_timestamps_us != expected_relative_us:
        raise RuntimeError(
            f"encoded frame timestamps differ from publisher-relative clock: {destination}"
        )
    return probe


def media_metadata(probe: dict[str, object], *, filename: str, timestamps_us: Sequence[int]) -> dict[str, object]:
    numerator, denominator = str(probe["avg_frame_rate"]).split("/", 1)
    fps = float(int(numerator) / int(denominator))
    return {
        "file": filename,
        "width": int(probe["width"]),
        "height": int(probe["height"]),
        "fps": fps,
        "num_frames": int(probe["nb_read_frames"]),
    }
