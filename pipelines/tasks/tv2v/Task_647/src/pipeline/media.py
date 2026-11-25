from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import av
import numpy as np

from .config import (
    EXPECTED_FPS,
    EXPECTED_FRAMES,
    EXPECTED_HEIGHT,
    EXPECTED_WIDTH,
    FPS_TOLERANCE,
    MAX_CHROMATIC_MASK_FRACTION,
    MAX_INTERMEDIATE_MASK_FRACTION,
    MAX_SEVERE_CHROMATIC_MASK_FRACTION,
    SEVERE_CHROMA_THRESHOLD,
)


@dataclass(frozen=True)
class StreamAudit:
    codec: str
    width: int
    height: int
    fps: float
    num_frames: int
    has_audio: bool
    grayscale_max_chroma: int | None = None
    chromatic_fraction: float | None = None
    severe_chromatic_fraction: float | None = None
    intermediate_fraction: float | None = None
    positive_fraction: float | None = None

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class PairAudit:
    input: StreamAudit
    target: StreamAudit

    def as_dict(self) -> dict[str, object]:
        return {"input": self.input.as_dict(), "target": self.target.as_dict()}


def remux_video_only(source: Path, destination: Path) -> None:
    with av.open(str(source), mode="r") as input_container:
        video_streams = list(input_container.streams.video)
        if len(video_streams) != 1:
            raise ValueError(f"{source} must contain exactly one video stream")
        input_stream = video_streams[0]
        if input_stream.codec_context.name != "h264":
            raise ValueError(f"{source} codec must be h264")
        with av.open(str(destination), mode="w", format="mp4") as output_container:
            output_stream = output_container.add_stream_from_template(input_stream)
            for packet in input_container.demux(input_stream):
                if packet.dts is None:
                    continue
                packet.stream = output_stream
                output_container.mux(packet)


def inspect_video(path: Path, *, mask: bool) -> StreamAudit:
    frame_count = 0
    total_pixels = 0
    intermediate_pixels = 0
    positive_pixels = 0
    max_chroma = 0
    chromatic_pixels = 0
    severe_chromatic_pixels = 0

    with av.open(str(path), mode="r") as container:
        video_streams = list(container.streams.video)
        audio_streams = list(container.streams.audio)
        if len(video_streams) != 1:
            raise ValueError(f"{path} must contain exactly one video stream")
        if audio_streams:
            raise ValueError(f"{path} must not contain audio")
        stream = video_streams[0]
        codec = stream.codec_context.name
        if codec != "h264":
            raise ValueError(f"{path} codec must be h264, got {codec}")
        width = int(stream.codec_context.width)
        height = int(stream.codec_context.height)
        if stream.average_rate is None:
            raise ValueError(f"{path} has no average frame rate")
        fps = float(stream.average_rate)

        for frame in container.decode(stream):
            frame_count += 1
            if mask:
                rgb = frame.to_ndarray(format="rgb24")
                high = rgb.max(axis=2).astype(np.int16)
                low = rgb.min(axis=2).astype(np.int16)
                max_chroma = max(max_chroma, int((high - low).max()))
                chroma = high - low
                chromatic_pixels += int(np.count_nonzero(chroma))
                severe_chromatic_pixels += int(
                    np.count_nonzero(chroma > SEVERE_CHROMA_THRESHOLD)
                )
                gray = rgb[:, :, 0]
                total_pixels += int(gray.size)
                intermediate_pixels += int(
                    np.count_nonzero((gray > 16) & (gray < 239))
                )
                positive_pixels += int(np.count_nonzero(gray >= 128))

    if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise ValueError(
            f"{path} dimensions must be {EXPECTED_WIDTH}x{EXPECTED_HEIGHT}, "
            f"got {width}x{height}"
        )
    if frame_count != EXPECTED_FRAMES:
        raise ValueError(f"{path} must decode to {EXPECTED_FRAMES} frames, got {frame_count}")
    if abs(fps - EXPECTED_FPS) > FPS_TOLERANCE:
        raise ValueError(f"{path} fps must be {EXPECTED_FPS}, got {fps}")

    if mask:
        if total_pixels == 0:
            raise ValueError(f"{path} decoded no mask pixels")
        intermediate_fraction = intermediate_pixels / total_pixels
        positive_fraction = positive_pixels / total_pixels
        chromatic_fraction = chromatic_pixels / total_pixels
        severe_chromatic_fraction = severe_chromatic_pixels / total_pixels
        if (
            chromatic_fraction > MAX_CHROMATIC_MASK_FRACTION
            or severe_chromatic_fraction > MAX_SEVERE_CHROMATIC_MASK_FRACTION
        ):
            raise ValueError(
                f"{path} has excessive chromatic mask pixels: "
                f"any={chromatic_fraction:.8f}, "
                f">{SEVERE_CHROMA_THRESHOLD}={severe_chromatic_fraction:.8f}, "
                f"max={max_chroma}"
            )
        if intermediate_fraction > MAX_INTERMEDIATE_MASK_FRACTION:
            raise ValueError(
                f"{path} has excessive intermediate mask pixels: "
                f"{intermediate_fraction:.8f}"
            )
        if positive_fraction <= 0:
            raise ValueError(f"{path} contains no positive pothole pixels")
        return StreamAudit(
            codec=codec,
            width=width,
            height=height,
            fps=fps,
            num_frames=frame_count,
            has_audio=False,
            grayscale_max_chroma=max_chroma,
            chromatic_fraction=chromatic_fraction,
            severe_chromatic_fraction=severe_chromatic_fraction,
            intermediate_fraction=intermediate_fraction,
            positive_fraction=positive_fraction,
        )

    return StreamAudit(
        codec=codec,
        width=width,
        height=height,
        fps=fps,
        num_frames=frame_count,
        has_audio=False,
    )


def audit_pair(input_path: Path, target_path: Path) -> PairAudit:
    input_audit = inspect_video(input_path, mask=False)
    target_audit = inspect_video(target_path, mask=True)
    if (
        input_audit.width != target_audit.width
        or input_audit.height != target_audit.height
        or input_audit.num_frames != target_audit.num_frames
        or abs(input_audit.fps - target_audit.fps) > FPS_TOLERANCE
    ):
        raise ValueError(f"Input and target are not temporally aligned: {input_path.parent}")
    return PairAudit(input=input_audit, target=target_audit)
