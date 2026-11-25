"""Limited-range exposure and visible-motion measurements for Task_334."""

from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import imageio_ffmpeg
import numpy as np

from .candidates import ShotSegment
from .config import NUM_FRAMES, VISUAL_ANALYSIS_SIZE


def anchor_frames(segment: ShotSegment) -> tuple[int, ...]:
    return (
        segment.start_frame,
        (segment.start_frame + segment.end_frame) // 2,
        segment.end_frame,
    )


def _performer_roi_mean(frame: np.ndarray, box: Any | None) -> float | None:
    if box is None:
        return None
    height, width = frame.shape
    left = max(0, min(width - 1, int(np.floor(float(box.left) * width))))
    top = max(0, min(height - 1, int(np.floor(float(box.top) * height))))
    right = max(left + 1, min(width, int(np.ceil(float(box.right) * width))))
    bottom = max(top + 1, min(height, int(np.ceil(float(box.bottom) * height))))
    return float(np.mean(frame[top:bottom, left:right], dtype=np.float64))


def segment_visual_metrics(
    frames: np.ndarray,
    segment: ShotSegment,
    detections: Mapping[int, Any | None],
) -> dict[str, Any]:
    """Measure exposure anchors and broad inter-frame pixel motion."""

    if frames.shape != (NUM_FRAMES, VISUAL_ANALYSIS_SIZE, VISUAL_ANALYSIS_SIZE):
        raise ValueError(f"unexpected limited-Y frame array shape: {frames.shape}")
    anchors = anchor_frames(segment)
    full_means = [float(np.mean(frames[frame], dtype=np.float64)) for frame in anchors]
    roi_means = [
        _performer_roi_mean(frames[frame], detections.get(frame)) for frame in anchors
    ]
    shot = frames[segment.start_frame : segment.end_frame + 1].astype(
        np.int16, copy=False
    )
    if len(shot) < 2:
        motion_score = 0.0
        pair_scores: list[float] = []
    else:
        differences = np.abs(np.diff(shot, axis=0))
        pair_scores = [
            float(np.percentile(frame_difference, 75.0))
            for frame_difference in differences
        ]
        motion_score = float(np.median(np.asarray(pair_scores, dtype=np.float64)))
    return {
        "limited_range_y": {
            "anchor_frames": list(anchors),
            "full_frame_means": [round(value, 6) for value in full_means],
            "performer_roi_means": [
                None if value is None else round(value, 6) for value in roi_means
            ],
            "minimum_full_frame_mean": round(min(full_means), 6),
            "minimum_performer_roi_mean": (
                None
                if any(value is None for value in roi_means)
                else round(min(float(value) for value in roi_means), 6)
            ),
        },
        "visible_motion": {
            "metric": "median_adjacent_frame_p75_absolute_limited_y_delta",
            "score": round(motion_score, 6),
            "adjacent_pair_count": len(pair_scores),
        },
    }


class VideoVisualAnalyzer:
    """Decode each 81-frame source video once and reuse it across candidates."""

    @staticmethod
    @lru_cache(maxsize=32)
    def _decode_cached(video_path_text: str) -> np.ndarray:
        video_path = Path(video_path_text)
        size = VISUAL_ANALYSIS_SIZE
        command = [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"scale={size}:{size}:flags=area,format=yuv444p,extractplanes=y",
            "-frames:v",
            str(NUM_FRAMES),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gray",
            "pipe:1",
        ]
        process = subprocess.run(command, check=True, capture_output=True)
        expected_bytes = NUM_FRAMES * size * size
        if len(process.stdout) != expected_bytes:
            raise ValueError(
                f"decoded limited-Y size mismatch for {video_path}: "
                f"expected {expected_bytes}, observed {len(process.stdout)}"
            )
        frames = np.frombuffer(process.stdout, dtype=np.uint8).reshape(
            NUM_FRAMES, size, size
        )
        frames.setflags(write=False)
        return frames

    def analyze_segment(
        self,
        video_path: Path,
        segment: ShotSegment,
        detections: Mapping[int, Any | None],
    ) -> dict[str, Any]:
        frames = self._decode_cached(str(video_path.resolve()))
        return segment_visual_metrics(frames, segment, detections)
