"""Deterministic Quick, Draw! stroke-order video renderer."""

from __future__ import annotations

import bisect
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

from core.base import video_metadata
from .config import (
    BLANK_LEAD_FRAMES,
    CANVAS_SIZE,
    DRAWING_FRAMES,
    FINAL_HOLD_FRAMES,
    FPS,
    FRAMES_PER_SAMPLE,
    LINE_THICKNESS,
    PADDING,
)

BACKGROUND = (250, 250, 250)
INK = (24, 24, 24)


def normalized_strokes(record: dict) -> list[list[tuple[int, int]]]:
    xs = [float(value) for stroke in record["drawing"] for value in stroke[0]]
    ys = [float(value) for stroke in record["drawing"] for value in stroke[1]]
    minimum_x, maximum_x = min(xs), max(xs)
    minimum_y, maximum_y = min(ys), max(ys)
    width = maximum_x - minimum_x
    height = maximum_y - minimum_y
    span = max(width, height)
    scale = (CANVAS_SIZE - 2 * PADDING) / span if span > 0 else 1.0
    offset_x = (CANVAS_SIZE - width * scale) / 2.0
    offset_y = (CANVAS_SIZE - height * scale) / 2.0
    return [
        [
            (
                int(round((float(x) - minimum_x) * scale + offset_x)),
                int(round((float(y) - minimum_y) * scale + offset_y)),
            )
            for x, y in zip(stroke[0], stroke[1])
        ]
        for stroke in record["drawing"]
    ]


def stroke_event_count(stroke: list[tuple[int, int]]) -> int:
    return max(1, len(stroke) - 1)


def reveal_events(strokes: list[list[tuple[int, int]]], order: list[int]):
    for stroke_index in order:
        stroke = strokes[stroke_index]
        if len(stroke) == 1:
            yield stroke_index, 0
        else:
            for point_index in range(1, len(stroke)):
                yield stroke_index, point_index


def stroke_frame_ranges(
    strokes: list[list[tuple[int, int]]],
    order: list[int],
    checkpoints: list[int],
) -> list[dict]:
    event_cursor = 0
    ranges = []
    for sequence_index, stroke_index in enumerate(order):
        count = stroke_event_count(strokes[stroke_index])
        first_event = event_cursor
        last_event = event_cursor + count - 1
        ranges.append(
            {
                "sequence_index": sequence_index,
                "source_stroke_index": stroke_index,
                "start_frame": BLANK_LEAD_FRAMES
                + bisect.bisect_right(checkpoints, first_event),
                "end_frame": BLANK_LEAD_FRAMES
                + bisect.bisect_right(checkpoints, last_event),
                "source_event_count": count,
                "source_event_start_index": first_event,
                "source_event_end_index_exclusive": event_cursor + count,
            }
        )
        event_cursor += count
    return ranges


def progressive_schedule(
    strokes: list[list[tuple[int, int]]], order: list[int]
) -> tuple[list[list[tuple[int, int]]], list[dict], list[int]]:
    """Build an exact-order, stroke-aware schedule with 63 drawing frames.

    When the drawing has at most 63 strokes, every sequence position receives
    one or more dedicated frames, so adjacent strokes can never be revealed in
    the same frame. Extra frames are assigned by sequence position, independent
    of point count; events inside each stroke remain in their stored direction.
    Drawings above 63 strokes use deterministic contiguous complete-stroke
    batches because an exclusive frame per stroke is mathematically impossible.
    """
    if sorted(order) != list(range(len(strokes))):
        raise ValueError("stroke order must be a complete permutation")
    stroke_events = [list(reveal_events(strokes, [stroke_index])) for stroke_index in order]
    schedule: list[list[tuple[int, int]]] = []
    checkpoints: list[int] = []
    completed_events = 0

    if len(order) <= DRAWING_FRAMES:
        base_frames, extra_frames = divmod(DRAWING_FRAMES, len(order))
        frame_budgets = [
            base_frames + (1 if sequence_index < extra_frames else 0)
            for sequence_index in range(len(order))
        ]
        for events, frame_budget in zip(stroke_events, frame_budgets):
            previous = 0
            for local_frame in range(frame_budget):
                checkpoint = (
                    (local_frame + 1) * len(events) + frame_budget - 1
                ) // frame_budget
                schedule.append(events[previous:checkpoint])
                completed_events += checkpoint - previous
                checkpoints.append(completed_events)
                previous = checkpoint
            if previous != len(events):
                raise AssertionError("dedicated stroke interval is incomplete")
    else:
        previous_stroke = 0
        for frame_index in range(DRAWING_FRAMES):
            stroke_checkpoint = (
                (frame_index + 1) * len(order) + DRAWING_FRAMES - 1
            ) // DRAWING_FRAMES
            frame_events = [
                event
                for events in stroke_events[previous_stroke:stroke_checkpoint]
                for event in events
            ]
            schedule.append(frame_events)
            completed_events += len(frame_events)
            checkpoints.append(completed_events)
            previous_stroke = stroke_checkpoint
        if previous_stroke != len(order):
            raise AssertionError("complete-stroke batches are incomplete")

    event_count = sum(len(events) for events in stroke_events)
    if (
        len(schedule) != DRAWING_FRAMES
        or len(checkpoints) != DRAWING_FRAMES
        or checkpoints != sorted(checkpoints)
        or checkpoints[-1] != event_count
    ):
        raise AssertionError("stroke-aware reveal schedule is incomplete")
    return schedule, stroke_frame_ranges(strokes, order, checkpoints), checkpoints


def _blank_frame() -> np.ndarray:
    return np.full((CANVAS_SIZE, CANVAS_SIZE, 3), BACKGROUND, dtype=np.uint8)


def apply_event(
    frame: np.ndarray,
    strokes: list[list[tuple[int, int]]],
    event: tuple[int, int],
) -> None:
    stroke_index, point_index = event
    stroke = strokes[stroke_index]
    if point_index == 0:
        cv2.circle(frame, stroke[0], max(1, LINE_THICKNESS // 2), INK, -1, cv2.LINE_AA)
    else:
        cv2.line(
            frame,
            stroke[point_index - 1],
            stroke[point_index],
            INK,
            LINE_THICKNESS,
            cv2.LINE_AA,
        )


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
    strokes = normalized_strokes(record)
    source_order = list(range(len(strokes)))
    reverse_order = list(reversed(source_order))
    input_schedule, input_ranges, input_checkpoints = progressive_schedule(
        strokes, source_order
    )
    target_schedule, target_ranges, target_checkpoints = progressive_schedule(
        strokes, reverse_order
    )
    input_frame = _blank_frame()
    target_frame = _blank_frame()
    input_writer = _video_writer(input_path)
    target_writer = _video_writer(target_path)
    try:
        for _ in range(BLANK_LEAD_FRAMES):
            input_writer.send(input_frame)
            target_writer.send(target_frame)
        for input_events, target_events in zip(input_schedule, target_schedule):
            for event in input_events:
                apply_event(input_frame, strokes, event)
            for event in target_events:
                apply_event(target_frame, strokes, event)
            input_writer.send(input_frame)
            target_writer.send(target_frame)
        for _ in range(FINAL_HOLD_FRAMES):
            input_writer.send(input_frame)
            target_writer.send(target_frame)
    finally:
        input_writer.close()
        target_writer.close()
    return {
        "blank_lead_frames": BLANK_LEAD_FRAMES,
        "drawing_frame_count": DRAWING_FRAMES,
        "final_hold_frames": FINAL_HOLD_FRAMES,
        "total_frame_count": FRAMES_PER_SAMPLE,
        "source_event_count": input_checkpoints[-1],
        "input_event_checkpoints": input_checkpoints,
        "target_event_checkpoints": target_checkpoints,
        "input_stroke_frame_ranges": input_ranges,
        "target_stroke_frame_ranges": target_ranges,
        "stroke_schedule_mode": (
            "dedicated-stroke-intervals" if len(strokes) <= DRAWING_FRAMES
            else "contiguous-complete-stroke-batches"
        ),
    }


def _mean_difference(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.mean(np.abs(left.astype(np.int16) - right.astype(np.int16))))


def validate_pair(input_path: Path, target_path: Path, expected_frames: int | None = None) -> None:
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
        raise ValueError("input and target media are not frame-aligned")
    frame_count = int(input_media["num_frames"])
    if expected_frames is not None and frame_count != expected_frames:
        raise ValueError("decoded frame count does not match the fixed 81-frame timeline")
    if frame_count != FRAMES_PER_SAMPLE:
        raise ValueError("Task_565 media must contain exactly 81 frames")
    captures = [cv2.VideoCapture(str(path)) for path in (input_path, target_path)]
    if not all(capture.isOpened() for capture in captures):
        raise ValueError("generated video is unreadable")
    first_frames = []
    last_frames = []
    observed = 0
    try:
        while True:
            decoded = [capture.read() for capture in captures]
            if not all(ok for ok, _ in decoded):
                if any(ok for ok, _ in decoded):
                    raise ValueError("input and target decoded frame counts differ")
                break
            frames = [frame for _, frame in decoded]
            if observed < BLANK_LEAD_FRAMES:
                if any(float(np.mean(frame)) < 240.0 or float(np.std(frame)) > 2.0 for frame in frames):
                    raise ValueError("lead-in frames must be blank")
            if observed == 0:
                first_frames = [frame.copy() for frame in frames]
            last_frames = [frame.copy() for frame in frames]
            observed += 1
    finally:
        for capture in captures:
            capture.release()
    if observed != frame_count:
        raise ValueError("reported and decoded frame counts differ")
    if _mean_difference(last_frames[0], last_frames[1]) > 2.0:
        raise ValueError("input and target do not end with the same completed sketch")
    if any(_mean_difference(first, last) < 0.05 for first, last in zip(first_frames, last_frames)):
        raise ValueError("video does not visibly progress from blank to complete")
