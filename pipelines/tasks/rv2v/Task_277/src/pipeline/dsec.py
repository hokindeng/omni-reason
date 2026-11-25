from __future__ import annotations

import bisect
import itertools
import subprocess
import zipfile
from pathlib import Path

import cv2
import h5py
import hdf5plugin  # noqa: F401 - registers the DSEC Blosc HDF5 filter
import numpy as np

from .config import (
    EVENT_WINDOW_US,
    FPS,
    HEIGHT,
    REFERENCE_FRAME_COUNT,
    TARGET_FRAME_COUNT,
    WIDTH,
)


def read_timestamps(path: Path) -> list[int]:
    values = [
        int(line.strip())
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not values or any(right <= left for left, right in itertools.pairwise(values)):
        raise ValueError("DSEC timestamps must be non-empty and strictly increasing")
    return values


def event_slice_bounds(
    timestamps, start_relative_us: int, end_relative_us: int
) -> tuple[int, int]:
    """Exact [start,end) bounds using only local HDF5 timestamp slices."""
    if start_relative_us < 0 or end_relative_us <= start_relative_us:
        raise ValueError("invalid event time window")
    ms_to_idx = timestamps.file["ms_to_idx"]
    event_count = int(timestamps.shape[0])
    start_ms = start_relative_us // 1000
    end_ms = (end_relative_us + 999) // 1000
    coarse_start = (
        int(ms_to_idx[min(start_ms, len(ms_to_idx) - 1)])
        if start_ms < len(ms_to_idx)
        else event_count
    )
    coarse_end = (
        int(ms_to_idx[min(end_ms, len(ms_to_idx) - 1)])
        if end_ms < len(ms_to_idx)
        else event_count
    )
    coarse_end = max(coarse_end, coarse_start)
    local = timestamps[coarse_start:coarse_end]
    return (
        coarse_start + bisect.bisect_left(local, start_relative_us),
        coarse_start + bisect.bisect_left(local, end_relative_us),
    )


def rectify_events(
    x: np.ndarray, y: np.ndarray, rectify_map: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mapped = rectify_map[y.astype(np.intp), x.astype(np.intp)]
    rx = np.rint(mapped[:, 0]).astype(np.int32)
    ry = np.rint(mapped[:, 1]).astype(np.int32)
    valid = (rx >= 0) & (rx < WIDTH) & (ry >= 0) & (ry < HEIGHT)
    return rx[valid], ry[valid], valid


def render_event_frame(
    x: np.ndarray, y: np.ndarray, polarity: np.ndarray, rectify_map: np.ndarray
) -> np.ndarray:
    rx, ry, valid = rectify_events(x, y, rectify_map)
    polarity = polarity[valid].astype(bool)
    positive = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    negative = np.zeros((HEIGHT, WIDTH), dtype=np.uint16)
    np.add.at(positive, (ry[polarity], rx[polarity]), 1)
    np.add.at(negative, (ry[~polarity], rx[~polarity]), 1)
    # Fixed cap keeps visualization semantics stable across event-density strata.
    pos = np.clip(positive, 0, 4).astype(np.float32) / 4.0
    neg = np.clip(negative, 0, 4).astype(np.float32) / 4.0
    frame = np.full((HEIGHT, WIDTH, 3), 127, dtype=np.float32)
    frame[..., 2] += 128 * pos  # positive events: red
    frame[..., 1] -= 96 * np.maximum(pos, neg)
    frame[..., 0] += 128 * neg  # negative events: blue
    return np.clip(frame, 0, 255).astype(np.uint8)


def decode_rgb_member(images_zip: zipfile.ZipFile, index: int) -> np.ndarray:
    name = f"{index:06d}.png"
    try:
        payload = images_zip.read(name)
    except KeyError as exc:
        raise ValueError(f"missing rectified RGB frame: {name}") from exc
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (1080, 1440):
        raise ValueError(f"unexpected DSEC rectified RGB frame: {name}")
    # Preserve the complete 4:3 RGB field of view; no crop and no cross-camera warp.
    return cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)


def encode_frames(
    frames: list[np.ndarray], destination: Path, expected_count: int
) -> None:
    if len(frames) != expected_count or any(
        frame.shape != (HEIGHT, WIDTH, 3) for frame in frames
    ):
        raise ValueError("canonical frame sequence mismatch")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-frames:v",
        str(expected_count),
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
        "-g",
        str(expected_count),
        "-keyint_min",
        str(expected_count),
        "-sc_threshold",
        "0",
        "-movflags",
        "+faststart",
        "-video_track_timescale",
        "90000",
        "-map_metadata",
        "-1",
        str(destination),
    ]
    process = subprocess.Popen(command, stdin=subprocess.PIPE)
    assert process.stdin is not None
    try:
        for frame in frames:
            process.stdin.write(frame.tobytes())
    finally:
        process.stdin.close()
    if process.wait() != 0:
        raise subprocess.CalledProcessError(process.returncode, command)


def render_window(
    events_h5: Path,
    rectify_h5: Path,
    images_zip_path: Path,
    timestamps_path: Path,
    target_start_frame: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict]:
    timestamps = read_timestamps(timestamps_path)
    if target_start_frame < REFERENCE_FRAME_COUNT:
        raise ValueError("target start does not provide the required RGB pre-roll")
    reference_timestamps = timestamps[
        target_start_frame - REFERENCE_FRAME_COUNT : target_start_frame
    ]
    selected = timestamps[target_start_frame : target_start_frame + TARGET_FRAME_COUNT]
    if (
        len(reference_timestamps) != REFERENCE_FRAME_COUNT
        or len(selected) != TARGET_FRAME_COUNT
    ):
        raise ValueError("source window does not contain 81 timestamps")
    input_frames: list[np.ndarray] = []
    target_frames: list[np.ndarray] = []
    reference_frames: list[np.ndarray] = []
    event_counts: list[int] = []
    with (
        h5py.File(events_h5, "r") as events,
        h5py.File(rectify_h5, "r") as rectification,
        zipfile.ZipFile(images_zip_path) as images,
    ):
        rectify_map = rectification["rectify_map"][...]
        if rectify_map.shape != (HEIGHT, WIDTH, 2):
            raise ValueError("DSEC rectify_map shape mismatch")
        t = events["events/t"]
        offset = int(events["t_offset"][()])
        event_first_global_us = offset + int(t[0])
        event_last_global_us = offset + int(t[-1])
        required_event_end_us = selected[-1] + EVENT_WINDOW_US
        if (
            selected[0] < event_first_global_us
            or required_event_end_us > event_last_global_us
        ):
            raise ValueError(
                "Event H5 temporal coverage does not contain every target-aligned 50 ms window"
            )
        for index in range(
            target_start_frame - REFERENCE_FRAME_COUNT, target_start_frame
        ):
            reference_frames.append(decode_rgb_member(images, index))
        for index, global_start in enumerate(selected):
            relative_start = global_start - offset
            left, right = event_slice_bounds(
                t, relative_start, relative_start + EVENT_WINDOW_US
            )
            x = events["events/x"][left:right]
            y = events["events/y"][left:right]
            p = events["events/p"][left:right]
            input_frames.append(render_event_frame(x, y, p, rectify_map))
            target_frames.append(decode_rgb_member(images, target_start_frame + index))
            event_counts.append(right - left)
    if reference_timestamps[-1] >= selected[0]:
        raise ValueError("Reference and Target timestamps overlap")
    return (
        reference_frames,
        input_frames,
        target_frames,
        {
            "reference_timestamp_start_us": reference_timestamps[0],
            "reference_timestamp_end_us": reference_timestamps[-1],
            "timestamp_start_us": selected[0],
            "timestamp_end_us": selected[-1],
            "last_reference_before_first_target": True,
            "reference_target_overlap_frames": 0,
            "event_window_us": EVENT_WINDOW_US,
            "event_first_global_us": event_first_global_us,
            "event_last_global_us": event_last_global_us,
            "required_event_end_us": required_event_end_us,
            "event_temporal_coverage": "PASS",
            "event_count_min": min(event_counts),
            "event_count_max": max(event_counts),
            "event_count_total": sum(event_counts),
        },
    )
