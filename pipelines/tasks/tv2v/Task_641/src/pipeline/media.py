"""Native ANAKIN media inspection and video-only remux helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import av
import numpy as np

from .config import (
    MAX_FPS_DELTA,
    MAX_PAIR_PTS_ERROR_SECONDS,
    MIN_DURATION_SECONDS,
    MIN_FRAMES,
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def probe_media(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    container = av.open(str(path), mode="r")
    try:
        videos = [stream for stream in container.streams if stream.type == "video"]
        audios = [stream for stream in container.streams if stream.type == "audio"]
        if len(videos) != 1:
            raise ValueError("media must contain exactly one video stream")
        stream = videos[0]
        if stream.codec_context.name != "h264":
            raise ValueError("source video codec must be H.264; no silent transcode")
        if stream.average_rate is None or stream.time_base is None:
            raise ValueError("video frame rate/time base is unavailable")

        pts_seconds: list[float] = []
        frame_hashes: list[str] = []
        black_frames = 0
        for frame in container.decode(stream):
            if frame.pts is None:
                raise ValueError("decoded frame has no presentation timestamp")
            pixels = frame.to_ndarray(format="rgb24")
            pts_seconds.append(float(frame.pts * stream.time_base))
            frame_hashes.append(hashlib.sha256(pixels.tobytes()).hexdigest())
            if float(np.mean(pixels)) < 3.0:
                black_frames += 1

        if len(frame_hashes) < MIN_FRAMES:
            raise ValueError(f"video has fewer than {MIN_FRAMES} decoded frames")
        if any(right <= left for left, right in zip(pts_seconds, pts_seconds[1:])):
            raise ValueError("video presentation timestamps are not strictly increasing")
        duration = pts_seconds[-1] - pts_seconds[0]
        if duration < MIN_DURATION_SECONDS:
            raise ValueError("video duration is below the task minimum")
        if len(set(frame_hashes)) <= 1:
            raise ValueError("video is decoded-static")
        black_fraction = black_frames / len(frame_hashes)
        if black_fraction > 0.98:
            raise ValueError("video is effectively all black")

        return {
            "path": str(path),
            "codec": stream.codec_context.name,
            "width": int(stream.width),
            "height": int(stream.height),
            "fps": float(stream.average_rate),
            "fps_rational": str(stream.average_rate),
            "num_frames": len(frame_hashes),
            "duration_seconds": duration,
            "pts_seconds": pts_seconds,
            "frame_hashes": frame_hashes,
            "audio_streams": len(audios),
            "black_frame_fraction": black_fraction,
            "sha256": sha256_file(path),
        }
    finally:
        container.close()


def check_pair(input_fact: dict[str, Any], target_fact: dict[str, Any]) -> dict[str, Any]:
    input_shape = (
        input_fact["width"],
        input_fact["height"],
        input_fact["num_frames"],
    )
    target_shape = (
        target_fact["width"],
        target_fact["height"],
        target_fact["num_frames"],
    )
    if input_shape != target_shape:
        raise ValueError("pair geometry/frame-count mismatch")
    fps_delta = abs(float(input_fact["fps"]) - float(target_fact["fps"]))
    if fps_delta > MAX_FPS_DELTA:
        raise ValueError("pair frame rates differ beyond task tolerance")
    max_pts_error = max(
        abs(left - right)
        for left, right in zip(
            input_fact["pts_seconds"], target_fact["pts_seconds"]
        )
    )
    if max_pts_error > MAX_PAIR_PTS_ERROR_SECONDS:
        raise ValueError("pair presentation timestamps differ beyond task tolerance")
    if input_fact["frame_hashes"] == target_fact["frame_hashes"]:
        raise ValueError("target is decoded-identical to input")
    return {
        "native_alignment": True,
        "fps_delta": fps_delta,
        "max_pts_error_seconds": max_pts_error,
        "semantic_edit_correctness": "requires human review",
    }


def remux_video_only(source: str | Path, destination: str | Path) -> None:
    source = Path(source)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite {destination}")
    input_container = av.open(str(source), mode="r")
    output_container = None
    try:
        input_streams = [
            stream for stream in input_container.streams if stream.type == "video"
        ]
        if len(input_streams) != 1:
            raise ValueError("media must contain exactly one video stream")
        input_stream = input_streams[0]
        output_container = av.open(
            str(destination), mode="w", format="mp4", options={"movflags": "+faststart"}
        )
        output_stream = output_container.add_stream_from_template(input_stream)
        for packet in input_container.demux(input_stream):
            if packet.dts is None:
                continue
            packet.stream = output_stream
            output_container.mux(packet)
    finally:
        if output_container is not None:
            output_container.close()
        input_container.close()


def verify_remux(source_fact: dict[str, Any], output_path: str | Path) -> dict[str, Any]:
    output_fact = probe_media(output_path)
    if output_fact["audio_streams"] != 0:
        raise ValueError("formal output must be video-only")
    if output_fact["frame_hashes"] != source_fact["frame_hashes"]:
        raise ValueError("video-only remux changed decoded frames")
    if (
        len(output_fact["pts_seconds"]) != len(source_fact["pts_seconds"])
        or max(
            abs(left - right)
            for left, right in zip(
                output_fact["pts_seconds"], source_fact["pts_seconds"]
            )
        )
        > MAX_PAIR_PTS_ERROR_SECONDS
    ):
        raise ValueError("video-only remux changed presentation timestamps")
    return output_fact
