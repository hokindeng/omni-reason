from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass

import numpy as np

from .config import (
    SOURCE_FPS,
    VISUAL_MOTION_PERSISTENCE_FRAMES,
    VISUAL_MOTION_PIXEL_THRESHOLD,
    VISUAL_MOTION_RATIO_THRESHOLD,
)


ANALYSIS_WIDTH = 160
ANALYSIS_HEIGHT = 120


@dataclass(frozen=True)
class VisualAudit:
    decoded_frame_count: int
    first_sustained_side_motion_frame: int
    peak_side_motion_ratio: float
    mean_side_motion_ratio: float
    mean_luma: float
    mean_luma_standard_deviation: float
    clipped_white_ratio: float
    clipped_black_ratio: float
    mean_spatial_gradient: float

    def to_dict(self) -> dict:
        return asdict(self)


def decode_episode_analysis_frames(
    *,
    ffmpeg: str,
    source_url: str,
    episode_from_timestamp: float,
    episode_length: int,
) -> np.ndarray:
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{episode_from_timestamp:.9f}",
        "-i",
        source_url,
        "-frames:v",
        str(episode_length),
        "-vf",
        f"fps={SOURCE_FPS},scale={ANALYSIS_WIDTH}:{ANALYSIS_HEIGHT}:flags=area",
        "-an",
        "-pix_fmt",
        "gray",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    result = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.returncode:
        raise ValueError("ffmpeg_visual_decode_failed")
    frame_bytes = ANALYSIS_WIDTH * ANALYSIS_HEIGHT
    if len(result.stdout) % frame_bytes:
        raise ValueError("analysis_rawvideo_byte_alignment")
    decoded_frames = len(result.stdout) // frame_bytes
    if decoded_frames != episode_length:
        raise ValueError(
            f"analysis_frame_count:{decoded_frames}:expected:{episode_length}"
        )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        decoded_frames,
        ANALYSIS_HEIGHT,
        ANALYSIS_WIDTH,
    )


def analyze_frames(frames: np.ndarray) -> VisualAudit:
    if (
        frames.ndim != 3
        or frames.shape[1:] != (ANALYSIS_HEIGHT, ANALYSIS_WIDTH)
        or frames.shape[0] < 2
        or frames.dtype != np.uint8
    ):
        raise ValueError("invalid_analysis_frames")
    deltas = np.abs(np.diff(frames.astype(np.int16), axis=0))
    moving = deltas >= VISUAL_MOTION_PIXEL_THRESHOLD
    side_width = round(ANALYSIS_WIDTH * 0.35)
    side_motion = np.concatenate(
        (moving[:, :, :side_width], moving[:, :, -side_width:]),
        axis=2,
    )
    motion_ratios = side_motion.mean(axis=(1, 2))
    above = motion_ratios >= VISUAL_MOTION_RATIO_THRESHOLD
    first_sustained = None
    persistence = VISUAL_MOTION_PERSISTENCE_FRAMES
    for index in range(0, len(above) - persistence + 1):
        if bool(above[index : index + persistence].all()):
            first_sustained = index + 1
            break
    if first_sustained is None:
        raise ValueError("no_sustained_visible_side_motion")

    sampled = frames[:: max(1, frames.shape[0] // 32)]
    spatial_x = np.abs(np.diff(sampled.astype(np.int16), axis=2))
    spatial_y = np.abs(np.diff(sampled.astype(np.int16), axis=1))
    spatial_gradient = (
        float(spatial_x.mean()) + float(spatial_y.mean())
    ) / 2.0
    frame_luma_std = sampled.reshape(sampled.shape[0], -1).std(axis=1)
    return VisualAudit(
        decoded_frame_count=int(frames.shape[0]),
        first_sustained_side_motion_frame=int(first_sustained),
        peak_side_motion_ratio=float(motion_ratios.max()),
        mean_side_motion_ratio=float(motion_ratios.mean()),
        mean_luma=float(sampled.mean()),
        mean_luma_standard_deviation=float(frame_luma_std.mean()),
        clipped_white_ratio=float((sampled >= 250).mean()),
        clipped_black_ratio=float((sampled <= 5).mean()),
        mean_spatial_gradient=spatial_gradient,
    )


def audit_episode_visuals(
    *,
    ffmpeg: str,
    source_url: str,
    episode_from_timestamp: float,
    episode_length: int,
) -> VisualAudit:
    frames = decode_episode_analysis_frames(
        ffmpeg=ffmpeg,
        source_url=source_url,
        episode_from_timestamp=episode_from_timestamp,
        episode_length=episode_length,
    )
    return analyze_frames(frames)
