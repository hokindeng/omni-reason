"""Task 64 corruption rendering, deterministic H.264 encoding, and media metrics."""

from __future__ import annotations

import json
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    CORRUPTION_END,
    CORRUPTION_START,
    ENCODE_CRF,
    FPS,
    FRAME_COUNT,
    HEIGHT,
    WIDTH,
)
from .eligibility import CandidateDecision, dilated_supports


@dataclass(frozen=True)
class RenderedPair:
    input_frames: np.ndarray
    target_frames: np.ndarray
    supports: tuple[np.ndarray, ...]


@dataclass(frozen=True)
class RoundTripMetrics:
    minimum_rgb_psnr_db: float
    minimum_bt601_luma_psnr_db: float
    minimum_bt601_luma_ssim: float


def validate_encoded_video(path: Path) -> None:
    completed = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,profile,pix_fmt,width,height,r_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    video_streams = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    if len(streams) != 1 or len(video_streams) != 1:
        raise ValueError(f"expected exactly one video stream and no audio: {path}")
    stream = video_streams[0]
    if (
        stream.get("codec_name") != "h264"
        or stream.get("profile") != "High"
        or stream.get("pix_fmt") != "yuv420p"
        or int(stream.get("width", 0)) != WIDTH
        or int(stream.get("height", 0)) != HEIGHT
        or int(stream.get("nb_frames", 0)) != FRAME_COUNT
    ):
        raise ValueError(f"encoded media contract mismatch: {path}: {stream}")
    numerator, denominator = stream["r_frame_rate"].split("/", 1)
    if abs(float(numerator) / float(denominator) - FPS) > 0.01:
        raise ValueError(
            f"encoded FPS contract mismatch: {path}: {stream['r_frame_rate']}"
        )


def lower_median_background(video: np.ndarray, segmentations: np.ndarray) -> np.ndarray:
    background = segmentations == 0
    counts = np.count_nonzero(background, axis=0)
    expanded = np.where(background[..., None], video.astype(np.int16), 256)
    ordered = np.sort(expanded, axis=0)
    lower_indices = np.maximum((counts - 1) // 2, 0)
    plate = np.take_along_axis(
        ordered,
        lower_indices[None, ..., None],
        axis=0,
    )[0]
    return np.clip(plate, 0, 255).astype(np.uint8)


def render_pair(
    video: np.ndarray,
    segmentations: np.ndarray,
    decision: CandidateDecision,
) -> RenderedPair:
    video = np.asarray(video)
    segmentations = np.asarray(segmentations)
    if video.shape != (FRAME_COUNT, HEIGHT, WIDTH, 3):
        raise ValueError(f"invalid source video shape: {video.shape}")
    if video.dtype != np.uint8:
        raise ValueError(f"invalid source video dtype: {video.dtype}")
    if decision.status != "eligible" or decision.segmentation_id is None:
        raise ValueError("render_pair requires an eligible preflight decision")
    supports = tuple(dilated_supports(segmentations, decision.segmentation_id))
    expected_support_pixels = tuple(int(item.sum()) for item in supports)
    if expected_support_pixels != tuple(decision.support_pixels_by_frame):
        raise ValueError("render-time support differs from preflight")
    background = lower_median_background(video, segmentations)
    input_frames = video.copy()
    for offset, support in enumerate(supports):
        frame_index = CORRUPTION_START + offset
        input_frames[frame_index][support] = background[support]
    for frame_index in range(FRAME_COUNT):
        if CORRUPTION_START <= frame_index <= CORRUPTION_END:
            support = supports[frame_index - CORRUPTION_START]
            if not np.array_equal(
                input_frames[frame_index][~support],
                video[frame_index][~support],
            ):
                raise ValueError("unaffected pixels changed before encoding")
        elif not np.array_equal(input_frames[frame_index], video[frame_index]):
            raise ValueError("context frame changed before encoding")
    return RenderedPair(
        input_frames=input_frames,
        target_frames=video.copy(),
        supports=supports,
    )


def encode_video(frames: np.ndarray, destination: Path) -> None:
    frames = np.ascontiguousarray(frames)
    if frames.shape != (FRAME_COUNT, HEIGHT, WIDTH, 3) or frames.dtype != np.uint8:
        raise ValueError(f"invalid frames for encoding: {frames.shape} {frames.dtype}")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s:v",
            f"{WIDTH}x{HEIGHT}",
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
            str(ENCODE_CRF),
            "-preset",
            "medium",
            "-threads",
            "4",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        input=frames.tobytes(),
        check=True,
    )
    validate_encoded_video(destination)


def decode_video(path: Path) -> np.ndarray:
    completed = subprocess.run(
        [
            "ffmpeg",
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
    expected_bytes = FRAME_COUNT * HEIGHT * WIDTH * 3
    if len(completed.stdout) != expected_bytes:
        raise ValueError(
            f"decoded byte count differs: expected={expected_bytes}, "
            f"observed={len(completed.stdout)}"
        )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        FRAME_COUNT,
        HEIGHT,
        WIDTH,
        3,
    )


def round_trip_metrics(
    encoded_path: Path, source_frames: np.ndarray
) -> RoundTripMetrics:
    from skimage.metrics import structural_similarity

    decoded = decode_video(encoded_path)
    rgb_psnr_values: list[float] = []
    luma_psnr_values: list[float] = []
    luma_ssim_values: list[float] = []
    for observed, source in zip(decoded, source_frames):
        difference = observed.astype(np.float64) - source.astype(np.float64)
        mse = float(np.mean(difference * difference))
        rgb_psnr_values.append(
            float("inf") if mse == 0 else 10.0 * math.log10(255.0**2 / mse)
        )
        observed_luma = (
            0.299 * observed[..., 0]
            + 0.587 * observed[..., 1]
            + 0.114 * observed[..., 2]
        )
        source_luma = (
            0.299 * source[..., 0] + 0.587 * source[..., 1] + 0.114 * source[..., 2]
        )
        luma_difference = observed_luma - source_luma
        luma_mse = float(np.mean(luma_difference * luma_difference))
        luma_psnr_values.append(
            float("inf")
            if luma_mse == 0
            else 10.0 * math.log10(255.0**2 / luma_mse)
        )
        luma_ssim_values.append(
            float(
                structural_similarity(
                    observed_luma,
                    source_luma,
                    data_range=255,
                )
            )
        )
    return RoundTripMetrics(
        minimum_rgb_psnr_db=min(rgb_psnr_values),
        minimum_bt601_luma_psnr_db=min(luma_psnr_values),
        minimum_bt601_luma_ssim=min(luma_ssim_values),
    )
