"""Decode and validate canonical Task_331 media pairs."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np

from .config import HEIGHT, WIDTH
from .models import Candidate


def _fps(reader: Any, role: str) -> float:
    metadata = reader.get_meta_data()
    value = metadata.get("fps")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
        raise ValueError(f"{role} video has no valid FPS")
    return float(value)


def validate_media_pair(
    input_path: Path,
    target_path: Path,
    candidate: Candidate,
) -> dict[str, dict[str, Any]]:
    if not input_path.is_file() or not target_path.is_file():
        raise ValueError("input or target video is missing")
    input_reader = imageio.get_reader(str(input_path), format="ffmpeg")
    target_reader = imageio.get_reader(str(target_path), format="ffmpeg")
    frame_count = 0
    changed_frames = 0
    try:
        input_fps = _fps(input_reader, "input")
        target_fps = _fps(target_reader, "target")
        if abs(input_fps - candidate.fps) > 1e-6:
            raise ValueError("input FPS disagrees with the candidate")
        if abs(target_fps - candidate.fps) > 1e-6:
            raise ValueError("target FPS disagrees with the candidate")
        sentinel = object()
        for input_frame, target_frame in itertools.zip_longest(
            input_reader,
            target_reader,
            fillvalue=sentinel,
        ):
            if input_frame is sentinel or target_frame is sentinel:
                raise ValueError("input and target frame counts differ")
            input_array = np.asarray(input_frame)
            target_array = np.asarray(target_frame)
            expected_shape = (HEIGHT, WIDTH, 3)
            if input_array.shape != expected_shape:
                raise ValueError(
                    f"input frame shape {input_array.shape} != {expected_shape}"
                )
            if target_array.shape != expected_shape:
                raise ValueError(
                    f"target frame shape {target_array.shape} != {expected_shape}"
                )
            changed_frames += int(not np.array_equal(input_array, target_array))
            frame_count += 1
    finally:
        input_reader.close()
        target_reader.close()
    if frame_count != candidate.frame_count:
        raise ValueError(
            f"decoded frame count {frame_count} != {candidate.frame_count}"
        )
    if changed_frames == 0:
        raise ValueError("input and target decoded frames are unexpectedly identical")
    item = {
        "width": WIDTH,
        "height": HEIGHT,
        "fps": candidate.fps,
        "num_frames": candidate.frame_count,
    }
    return {"input": dict(item), "target": dict(item)}
