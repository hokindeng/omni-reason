"""Decoded-frame semantic splitting and media inspection."""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Iterable


MIN_FULL_FRAMES = 48
MAX_FULL_FRAMES = 900


@dataclass(frozen=True)
class SplitPlan:
    decoded_frames: int
    split_frame: int
    input_frames: int
    target_frames: int


def split_frame_from_seconds(seconds: float, fps: int = 30) -> int:
    if seconds <= 0 or fps <= 0:
        raise ValueError("split seconds and FPS must be positive")
    # Manim's renderer time marks the first frame of the following phase.
    return int(round(seconds * fps))


def make_split_plan(decoded_frames: int, split_frame: int) -> SplitPlan:
    if decoded_frames < MIN_FULL_FRAMES:
        raise ValueError(f"full render must contain at least {MIN_FULL_FRAMES} decoded frames")
    if decoded_frames > MAX_FULL_FRAMES:
        raise ValueError(f"full render exceeds the {MAX_FULL_FRAMES}-frame safety bound")
    if split_frame < 15 or decoded_frames - split_frame < 15:
        raise ValueError("both semantic phases must contain at least 15 decoded frames")
    return SplitPlan(decoded_frames, split_frame, split_frame, decoded_frames - split_frame)


def _video_facts(path: Path) -> tuple[int, int, int, Fraction]:
    import av

    with av.open(str(path)) as container:
        if len(container.streams.video) != 1:
            raise ValueError(f"expected exactly one video stream: {path}")
        if container.streams.audio:
            raise ValueError(f"audio is not allowed: {path}")
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate
        if rate is None:
            raise ValueError(f"missing frame rate: {path}")
        count = sum(1 for _ in container.decode(stream))
        return count, stream.codec_context.width, stream.codec_context.height, Fraction(rate)


def _new_output(path: Path, width: int, height: int, rate: Fraction):
    import av

    container = av.open(str(path), mode="w", format="mp4")
    container.metadata.clear()
    stream = container.add_stream("libx264", rate=rate)
    stream.width = width
    stream.height = height
    stream.pix_fmt = "yuv420p"
    stream.options = {
        "crf": "0",
        "preset": "medium",
        "threads": "1",
        "x264-params": "keyint=1:min-keyint=1:scenecut=0:open-gop=0:bframes=0",
    }
    return container, stream


def split_video_by_decoded_frames(
    source: Path,
    input_path: Path,
    target_path: Path,
    *,
    split_frame: int,
) -> SplitPlan:
    import av

    count, width, height, rate = _video_facts(source)
    if width != 1920 or height != 1080 or rate != Fraction(30, 1):
        raise ValueError("formal Manim render must be exactly 1920x1080 at 30 FPS")
    plan = make_split_plan(count, split_frame)
    input_path.parent.mkdir(parents=True, exist_ok=True)
    input_container, input_stream = _new_output(input_path, width, height, rate)
    target_container, target_stream = _new_output(target_path, width, height, rate)
    input_index = target_index = 0
    try:
        with av.open(str(source)) as source_container:
            source_stream = source_container.streams.video[0]
            for source_index, frame in enumerate(source_container.decode(source_stream)):
                if source_index < plan.split_frame:
                    output_container, output_stream, output_index = input_container, input_stream, input_index
                    input_index += 1
                else:
                    output_container, output_stream, output_index = target_container, target_stream, target_index
                    target_index += 1
                frame = frame.reformat(width=width, height=height, format="yuv420p")
                frame.pts = output_index
                frame.time_base = Fraction(rate.denominator, rate.numerator)
                for packet in output_stream.encode(frame):
                    output_container.mux(packet)
        for packet in input_stream.encode(None):
            input_container.mux(packet)
        for packet in target_stream.encode(None):
            target_container.mux(packet)
    finally:
        input_container.close()
        target_container.close()
    if input_index != plan.input_frames or target_index != plan.target_frames:
        raise RuntimeError("split frame accounting failed")
    return plan


def inspect_video(path: Path) -> tuple[OrderedDict, dict]:
    import av
    import numpy as np

    with av.open(str(path)) as container:
        if len(container.streams.video) != 1 or container.streams.audio:
            raise ValueError(f"media stream contract failed: {path}")
        stream = container.streams.video[0]
        rate = Fraction(stream.average_rate or stream.guessed_rate)
        hashes: list[str] = []
        stdevs: list[float] = []
        for frame in container.decode(stream):
            rgb = frame.to_ndarray(format="rgb24")
            hashes.append(hashlib.sha256(rgb.tobytes()).hexdigest())
            stdevs.append(float(np.std(rgb)))
        if not hashes:
            raise ValueError(f"video contains no decoded frames: {path}")
        media = OrderedDict(
            [
                ("file", path.name),
                ("width", stream.codec_context.width),
                ("height", stream.codec_context.height),
                ("fps", float(rate)),
                ("num_frames", len(hashes)),
            ]
        )
        facts = {
            "fps_fraction": f"{rate.numerator}/{rate.denominator}",
            "codec": stream.codec_context.name,
            "pixel_format": stream.codec_context.format.name,
            "audio_streams": len(container.streams.audio),
            "first_frame_rgb_sha256": hashes[0],
            "last_frame_rgb_sha256": hashes[-1],
            "decoded_sequence_sha256": hashlib.sha256("".join(hashes).encode("ascii")).hexdigest(),
            "unique_decoded_frames": len(set(hashes)),
            "minimum_rgb_stdev": min(stdevs),
            "nonblank_frame_fraction": sum(value >= 1.0 for value in stdevs) / len(stdevs),
        }
        return media, facts


def decoded_hashes_at(path: Path, indices: Iterable[int]) -> dict[int, str]:
    import av

    wanted = set(indices)
    found: dict[int, str] = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        for index, frame in enumerate(container.decode(stream)):
            if index in wanted:
                found[index] = hashlib.sha256(frame.to_ndarray(format="rgb24").tobytes()).hexdigest()
    if set(found) != wanted:
        raise ValueError(f"missing requested decoded frames: {wanted - set(found)}")
    return found


def compare_boundary_frames(input_path: Path, target_path: Path) -> OrderedDict:
    """Measure decoded RGB similarity across the semantic clip boundary.

    Separate H.264 GOPs can decode a static canvas with tiny edge-level colour
    differences, so continuity is measured rather than requiring byte equality.
    """
    import av
    import numpy as np

    input_last = None
    with av.open(str(input_path)) as container:
        stream = container.streams.video[0]
        for frame in container.decode(stream):
            input_last = frame.to_ndarray(format="rgb24")
    if input_last is None:
        raise ValueError("Input has no decoded boundary frame")
    with av.open(str(target_path)) as container:
        stream = container.streams.video[0]
        target_first = next(container.decode(stream), None)
        if target_first is None:
            raise ValueError("Target has no decoded boundary frame")
        target_array = target_first.to_ndarray(format="rgb24")
    if input_last.shape != target_array.shape:
        raise ValueError("boundary frames have different shapes")
    difference = np.abs(input_last.astype(np.int16) - target_array.astype(np.int16))
    channels = difference.size
    return OrderedDict(
        [
            ("mean_absolute_rgb_delta", float(difference.mean())),
            ("maximum_absolute_rgb_delta", int(difference.max())),
            ("changed_channel_fraction", float(np.count_nonzero(difference) / channels)),
            ("large_change_channel_fraction", float(np.count_nonzero(difference >= 32) / channels)),
        ]
    )


def validate_boundary_similarity(facts: dict) -> None:
    if facts["mean_absolute_rgb_delta"] > 0.1:
        raise ValueError("semantic boundary mean RGB delta is too large")
    if facts["changed_channel_fraction"] > 0.01:
        raise ValueError("semantic boundary changes too many RGB channels")
    if facts["large_change_channel_fraction"] > 0.001:
        raise ValueError("semantic boundary contains a material visual change")
