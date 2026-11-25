"""Deterministic Quick, Draw! vector-to-video rendering."""

from __future__ import annotations

from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from core.base import video_metadata
from .config import (
    CANVAS_SIZE,
    FINAL_HOLD_FRAMES,
    FPS,
    INPUT_KEYFRAME_STRIDE_FRAMES,
    LINE_THICKNESS,
    MAX_DRAW_FRAMES,
    MIN_DRAW_FRAMES,
    PADDING,
    START_CUE_DRAWING_RATIO,
    START_CUE_MAX_FRAMES,
    START_CUE_MIN_FRAMES,
)

BACKGROUND = (250, 250, 250)
INK = (24, 24, 24)
START_CUE = (220, 105, 25)


def _normalized_strokes(record: dict) -> list[list[tuple[int, int, int]]]:
    xs = [float(value) for stroke in record["drawing"] for value in stroke[0]]
    ys = [float(value) for stroke in record["drawing"] for value in stroke[1]]
    minimum_x, maximum_x = min(xs), max(xs)
    minimum_y, maximum_y = min(ys), max(ys)
    width = maximum_x - minimum_x
    height = maximum_y - minimum_y
    if max(width, height) <= 0:
        raise ValueError("drawing bounding box is empty")
    scale = (CANVAS_SIZE - 2 * PADDING) / max(width, height)
    offset_x = (CANVAS_SIZE - width * scale) / 2.0
    offset_y = (CANVAS_SIZE - height * scale) / 2.0
    normalized: list[list[tuple[int, int, int]]] = []
    for stroke in record["drawing"]:
        normalized.append(
            [
                (
                    int(round((float(x) - minimum_x) * scale + offset_x)),
                    int(round((float(y) - minimum_y) * scale + offset_y)),
                    int(time),
                )
                for x, y, time in zip(*stroke)
            ]
        )
    return normalized


def _timing(strokes: list[list[tuple[int, int, int]]]) -> tuple[int, int, int]:
    first_time = strokes[0][0][2]
    last_time = strokes[-1][-1][2]
    source_duration = last_time - first_time
    if source_duration <= 0:
        raise ValueError("drawing duration must be positive")
    natural_frames = int(round(source_duration / 1000.0 * FPS)) + 1
    drawing_frames = min(MAX_DRAW_FRAMES, max(MIN_DRAW_FRAMES, natural_frames))
    return first_time, last_time, drawing_frames


def _frame_index(time: int, first_time: int, last_time: int, drawing_frames: int) -> int:
    ratio = (time - first_time) / (last_time - first_time)
    return min(drawing_frames - 1, max(0, int(round(ratio * (drawing_frames - 1)))))


def _start_cue_frames(drawing_frames: int) -> int:
    """Return a visible but bounded start-point cue duration."""
    return min(
        START_CUE_MAX_FRAMES,
        max(START_CUE_MIN_FRAMES, int(round(drawing_frames * START_CUE_DRAWING_RATIO))),
    )


def _input_keyframe_indices(
    drawing_frames: int, drawing_start_frame: int | None = None
) -> list[int]:
    """Return fine-grained global Target-frame anchors exposed by sparse Input."""
    if drawing_frames <= 1:
        raise ValueError("drawing must contain multiple frames")
    if drawing_start_frame is None:
        drawing_start_frame = _start_cue_frames(drawing_frames)
    local_indices = list(
        range(0, drawing_frames - 1, INPUT_KEYFRAME_STRIDE_FRAMES)
    )
    local_indices.append(drawing_frames - 1)
    return [drawing_start_frame + index for index in local_indices]


def _input_frame_index(
    frame_index: int, drawing_frames: int, drawing_start_frame: int | None = None
) -> int | None:
    """Map a global video frame to the most recent sparse Target anchor."""
    if drawing_start_frame is None:
        drawing_start_frame = _start_cue_frames(drawing_frames)
    if frame_index < drawing_start_frame:
        return None
    local_frame_index = frame_index - drawing_start_frame
    if local_frame_index >= drawing_frames - 1:
        return drawing_start_frame + drawing_frames - 1
    return drawing_start_frame + (
        local_frame_index // INPUT_KEYFRAME_STRIDE_FRAMES
    ) * INPUT_KEYFRAME_STRIDE_FRAMES


def _start_cue_frame(start_point: tuple[int, int], cue_index: int) -> np.ndarray:
    """Render a deterministic pulsing guide at the first source stroke location."""
    frame = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), BACKGROUND, dtype=np.uint8)
    radius = 10 + (cue_index % 6) // 3 * 3
    cv2.circle(frame, start_point, radius, START_CUE, 3, cv2.LINE_AA)
    cv2.circle(frame, start_point, 3, START_CUE, -1, cv2.LINE_AA)
    return frame


def _draw_until(
    strokes: list[list[tuple[int, int, int]]],
    frame_index: int,
    first_time: int,
    last_time: int,
    drawing_frames: int,
) -> np.ndarray:
    frame = np.full((CANVAS_SIZE, CANVAS_SIZE, 3), BACKGROUND, dtype=np.uint8)
    for stroke in strokes:
        for start, end in zip(stroke, stroke[1:]):
            if _frame_index(end[2], first_time, last_time, drawing_frames) > frame_index:
                break
            cv2.line(
                frame,
                (start[0], start[1]),
                (end[0], end[1]),
                INK,
                LINE_THICKNESS,
                cv2.LINE_AA,
            )
    return frame


def _video_writer(path: Path):
    writer = imageio_ffmpeg.write_frames(
        str(path),
        (CANVAS_SIZE, CANVAS_SIZE),
        pix_fmt_in="bgr24",
        pix_fmt_out="yuv420p",
        fps=FPS,
        quality=None,
        codec="libx264",
        macro_block_size=16,
        ffmpeg_log_level="error",
        output_params=[
            "-preset",
            "medium",
            "-crf",
            "18",
            "-movflags",
            "+faststart",
            "-threads",
            "1",
        ],
    )
    writer.send(None)
    return writer


def _encoding(path: Path) -> dict:
    reader = imageio_ffmpeg.read_frames(str(path), pix_fmt="rgb24")
    try:
        return next(reader)
    finally:
        reader.close()


def render_pair(record: dict, input_path: Path, target_path: Path) -> dict:
    strokes = _normalized_strokes(record)
    first_time, last_time, drawing_frames = _timing(strokes)
    drawing_start_frame = _start_cue_frames(drawing_frames)
    total_frames = drawing_start_frame + drawing_frames + FINAL_HOLD_FRAMES
    input_keyframe_indices = _input_keyframe_indices(drawing_frames, drawing_start_frame)
    start_point = strokes[0][0][:2]
    input_writer = _video_writer(input_path)
    target_writer = _video_writer(target_path)
    current_input_index = None
    current_input_frame = None
    try:
        for frame_index in range(total_frames):
            if frame_index < drawing_start_frame:
                input_writer.send(_start_cue_frame(start_point, frame_index))
                target_writer.send(
                    np.full((CANVAS_SIZE, CANVAS_SIZE, 3), BACKGROUND, dtype=np.uint8)
                )
                continue
            target_drawing_index = min(
                frame_index - drawing_start_frame, drawing_frames - 1
            )
            input_frame_index = _input_frame_index(
                frame_index, drawing_frames, drawing_start_frame
            )
            if input_frame_index is None:
                raise AssertionError("drawing frame unexpectedly mapped to start cue")
            if input_frame_index != current_input_index:
                current_input_frame = _draw_until(
                    strokes,
                    input_frame_index - drawing_start_frame,
                    first_time,
                    last_time,
                    drawing_frames,
                )
                current_input_index = input_frame_index
            input_writer.send(current_input_frame)
            target_writer.send(
                _draw_until(
                    strokes,
                    target_drawing_index,
                    first_time,
                    last_time,
                    drawing_frames,
                )
            )
    finally:
        input_writer.close()
        target_writer.close()
    stroke_ranges = [
        {
            "start_frame": drawing_start_frame
            + _frame_index(stroke[0][2], first_time, last_time, drawing_frames),
            "end_frame": drawing_start_frame
            + _frame_index(stroke[-1][2], first_time, last_time, drawing_frames),
        }
        for stroke in strokes
    ]
    return {
        "source_duration_ms": last_time - first_time,
        "drawing_frame_count": drawing_frames,
        "drawing_start_frame": drawing_start_frame,
        "total_frame_count": total_frames,
        "input_start_cue_frames": drawing_start_frame,
        "input_start_point_xy": list(start_point),
        "input_keyframe_indices": input_keyframe_indices,
        "input_keyframe_count": len(input_keyframe_indices),
        "stroke_frame_ranges": stroke_ranges,
    }


def _read_frames(path: Path) -> list[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    capture.release()
    if not frames:
        raise ValueError(f"video has no decoded frames: {path}")
    return frames


def validate_pair(input_path: Path, target_path: Path) -> None:
    for path in (input_path, target_path):
        encoding = _encoding(path)
        if encoding["codec"] != "h264":
            raise ValueError(f"video codec is not browser-compatible H.264: {path}")
        if not encoding["pix_fmt"].startswith("yuv420p"):
            raise ValueError(f"video pixel format is not yuv420p: {path}")
        payload = path.read_bytes()
        if payload.find(b"moov") >= payload.find(b"mdat"):
            raise ValueError(f"video is not fast-start optimized: {path}")
    input_media = video_metadata(input_path)
    target_media = video_metadata(target_path)
    if input_media != target_media:
        raise ValueError(f"input/target media alignment mismatch: {input_media} != {target_media}")
    input_frames = _read_frames(input_path)
    target_frames = _read_frames(target_path)
    if len(input_frames) != len(target_frames):
        raise ValueError("input and target decoded frame counts differ")
    possible_drawing_frames = [
        drawing_frames
        for drawing_frames in range(MIN_DRAW_FRAMES, MAX_DRAW_FRAMES + 1)
        if drawing_frames + _start_cue_frames(drawing_frames) + FINAL_HOLD_FRAMES
        == len(target_frames)
    ]
    if len(possible_drawing_frames) != 1:
        raise ValueError("video length does not map to one canonical drawing duration")
    drawing_frames = possible_drawing_frames[0]
    drawing_start_frame = _start_cue_frames(drawing_frames)
    input_keyframes = _input_keyframe_indices(drawing_frames, drawing_start_frame)
    if any(
        end - start > INPUT_KEYFRAME_STRIDE_FRAMES
        for start, end in zip(input_keyframes, input_keyframes[1:])
    ):
        raise ValueError("input drawing anchors are not fine-grained")
    input_first, input_last = input_frames[0], input_frames[-1]
    target_first, target_last = target_frames[0], target_frames[-1]
    if float(np.mean(np.abs(input_first.astype(np.int16) - input_last.astype(np.int16)))) < 2.0:
        raise ValueError("input video does not show sparse drawing progress")
    if float(np.mean(np.abs(target_first.astype(np.int16) - target_last.astype(np.int16)))) < 2.0:
        raise ValueError("target video does not show drawing progress")
    if float(np.mean(np.abs(input_last.astype(np.int16) - target_last.astype(np.int16)))) > 2.0:
        raise ValueError("final input/target geometry does not match")
    for frame_index in range(drawing_start_frame):
        target_frame = target_frames[frame_index]
        if float(np.mean(target_frame)) < 240.0 or float(np.std(target_frame)) > 2.0:
            raise ValueError(f"target frame {frame_index} is not blank during start cue")
        cue_difference = float(
            np.mean(
                np.abs(
                    input_frames[frame_index].astype(np.int16)
                    - target_frames[frame_index].astype(np.int16)
                )
            )
        )
        if cue_difference < 0.05:
            raise ValueError(f"input frame {frame_index} does not show the start-point cue")
    has_visible_inbetween_gap = False
    for frame_index in range(drawing_start_frame, len(input_frames)):
        input_frame = input_frames[frame_index]
        anchor_index = _input_frame_index(
            frame_index, drawing_frames, drawing_start_frame
        )
        if anchor_index is None:
            raise AssertionError("drawing frame unexpectedly mapped to start cue")
        anchor_frame = target_frames[anchor_index]
        difference = float(
            np.mean(np.abs(input_frame.astype(np.int16) - anchor_frame.astype(np.int16)))
        )
        if difference > 2.0:
            raise ValueError(
                f"input frame {frame_index} does not match sparse target anchor {anchor_index}"
            )
        aligned_difference = float(
            np.mean(
                np.abs(
                    input_frame.astype(np.int16)
                    - target_frames[frame_index].astype(np.int16)
                )
            )
        )
        if aligned_difference > 0.5:
            has_visible_inbetween_gap = True
    if not has_visible_inbetween_gap:
        raise ValueError("input does not omit a visible in-between drawing state")
