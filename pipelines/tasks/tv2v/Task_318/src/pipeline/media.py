"""Frame IO, deterministic H.264 encoding, and media probing."""

from __future__ import annotations

from itertools import chain
from pathlib import Path
from typing import Iterable

import cv2
import imageio_ffmpeg
import numpy as np

from .config import ENCODER_CODEC, ENCODER_PIXEL_FORMAT, ENCODER_PRESET, ENCODER_QP


def read_rgb(path: Path) -> np.ndarray:
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"unreadable source frame: {path}")
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def encode_rgb(frames: Iterable[np.ndarray], output: Path, fps: int) -> dict[str, int | float]:
    iterator = iter(frames)
    try:
        first = next(iterator)
    except StopIteration as error:
        raise ValueError("cannot encode an empty frame sequence") from error
    if first.ndim != 3 or first.shape[2] != 3 or first.dtype != np.uint8:
        raise ValueError("encoder expects uint8 RGB frames")
    height, width = first.shape[:2]
    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(output),
        (width, height),
        fps=fps,
        codec=ENCODER_CODEC,
        pix_fmt_in="rgb24",
        pix_fmt_out=ENCODER_PIXEL_FORMAT,
        output_params=[
            "-qp",
            ENCODER_QP,
            "-preset",
            ENCODER_PRESET,
            "-profile:v",
            "high",
            "-level:v",
            "4.2",
            "-bf",
            "0",
            "-x264-params",
            "keyint=48:min-keyint=48:scenecut=0:rc-lookahead=0:sync-lookahead=0:mbtree=0",
            "-movflags",
            "+faststart",
            "-map_metadata",
            "-1",
        ],
        macro_block_size=1,
    )
    writer.send(None)
    count = 0
    try:
        for frame in chain((first,), iterator):
            if frame.shape != first.shape or frame.dtype != np.uint8:
                raise ValueError("all encoded frames must share geometry and uint8 dtype")
            writer.send(np.ascontiguousarray(frame))
            count += 1
    finally:
        writer.close()
    observed = probe_video(output)
    if observed != {"width": width, "height": height, "fps": float(fps), "num_frames": count}:
        raise ValueError(f"encoded video properties mismatch: {observed}")
    return observed


def decode_rgb(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    frames: list[np.ndarray] = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f"video contains no decodable frames: {path}")
    return frames


def probe_video(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    observed = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(observed.values()) <= 0:
        raise ValueError(f"invalid video properties: {path}: {observed}")
    return observed
