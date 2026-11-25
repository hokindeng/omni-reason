"""Deterministic complete-video action timeline rendering."""

from __future__ import annotations

import subprocess
from pathlib import Path

import cv2
import imageio_ffmpeg

from .mapping import action_color_mapping


def allocate_rows(segments: list[dict]) -> tuple[list[dict], int]:
    ordered = sorted(
        (dict(segment) for segment in segments),
        key=lambda item: (
            item["frame_ids"][0], item["frame_ids"][1], item["label_id"], item["id"]
        ),
    )
    ends: list[int] = []
    for segment in ordered:
        start, end = segment["frame_ids"]
        row = next(
            (index for index, prior_end in enumerate(ends) if prior_end < start),
            len(ends),
        )
        if row == len(ends):
            ends.append(end)
        else:
            ends[row] = end
        segment["_row"] = row
    return ordered, max(1, len(ends))


def transcode(source: Path, destination: Path) -> None:
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def render(
    source: Path, destination: Path, raw_segments: list[dict]
) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise ValueError(f"unreadable source video: {source}")
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if min(fps, width, height, total) <= 0:
        raise ValueError("invalid source media properties")
    segments, row_count = allocate_rows(raw_segments)
    color_by_label_id = {
        item["label_id"]: tuple(reversed(item["active_color_rgb"]))
        for item in action_color_mapping(raw_segments)
    }
    panel_height = min(round(height * 0.30), max(96, round(height * 0.18)))
    row_height = max(18, (panel_height - 12) // row_count)
    temporary = destination.with_suffix(".avi")
    writer = cv2.VideoWriter(
        str(temporary), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height)
    )
    if not writer.isOpened():
        raise RuntimeError("cannot open target video writer")
    frame_id = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            y0 = height - panel_height
            cv2.rectangle(frame, (0, y0), (width - 1, height - 1), (25, 25, 25), -1)
            for segment in segments:
                start, end = segment["frame_ids"]
                x1 = round(start / max(1, total - 1) * (width - 1))
                x2 = max(x1 + 1, round(end / max(1, total - 1) * (width - 1)))
                top = y0 + 4 + segment["_row"] * row_height
                bottom = min(height - 4, top + row_height - 3)
                active = start <= frame_id <= end
                color = (
                    color_by_label_id[int(segment["label_id"])]
                    if active
                    else (65, 65, 65)
                )
                cv2.rectangle(frame, (x1, top), (x2, bottom), color, -1)
                cv2.rectangle(
                    frame,
                    (x1, top),
                    (x2, bottom),
                    (255, 255, 255) if active else (150, 150, 150),
                    2 if active else 1,
                )
            cursor = round(frame_id / max(1, total - 1) * (width - 1))
            cv2.line(frame, (cursor, y0), (cursor, height - 1), (255, 255, 255), 2)
            writer.write(frame)
            frame_id += 1
    finally:
        capture.release()
        writer.release()
    if frame_id != total:
        temporary.unlink(missing_ok=True)
        raise ValueError(f"decode frame count mismatch: {frame_id} != {total}")
    try:
        transcode(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return {"width": width, "height": height, "fps": fps, "num_frames": frame_id}
