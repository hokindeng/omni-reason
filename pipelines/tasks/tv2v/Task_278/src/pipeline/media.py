"""PyAV media census, deterministic browser-ready encoding, and frame audits."""

from __future__ import annotations

import hashlib
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from . import config


@dataclass(frozen=True)
class MediaInfo:
    width: int
    height: int
    fps: Fraction
    frames: int
    codec: str
    pixel_format: str

    def metadata(self, role: str) -> dict[str, object]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.frames,
        }


@dataclass(frozen=True)
class VideoScan:
    info: MediaInfo
    frame_hashes: tuple[str, ...]
    sampled_mad: tuple[float | None, ...]


@dataclass(frozen=True)
class EncodedVideoPair:
    input_info: MediaInfo
    target_info: MediaInfo
    qp: str


class SizeCeilingExceededError(ValueError):
    """The pair remains too large after every frozen common-QP attempt."""

    def __init__(self, *, input_bytes: int, target_bytes: int) -> None:
        self.input_bytes = input_bytes
        self.target_bytes = target_bytes
        self.allowed_common_qps = tuple(config.OUTPUT_QP_CANDIDATES)
        self.per_video_size_ceiling_bytes = config.OUTPUT_MAX_BYTES
        super().__init__(
            "browser-ready pair exceeds the frozen per-video size ceiling at "
            f"every allowed common QP {self.allowed_common_qps}: "
            f"input={input_bytes}, target={target_bytes}, "
            f"ceiling={self.per_video_size_ceiling_bytes}"
        )

    def exclusion_record(self) -> dict[str, object]:
        return {
            "reason": "encoded-pair-exceeds-size-ceiling",
            "allowed_common_qps": list(self.allowed_common_qps),
            "input_video_bytes_at_final_qp": self.input_bytes,
            "target_video_bytes_at_final_qp": self.target_bytes,
            "per_video_size_ceiling_bytes": self.per_video_size_ceiling_bytes,
        }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _stream_info(stream, decoded_frames: int) -> MediaInfo:
    if stream.average_rate is None:
        raise ValueError("video stream has no average frame rate")
    return MediaInfo(
        width=int(stream.codec_context.width),
        height=int(stream.codec_context.height),
        fps=Fraction(stream.average_rate),
        frames=decoded_frames,
        codec=str(stream.codec_context.name),
        pixel_format=str(stream.codec_context.pix_fmt),
    )


def _packed_gray(frame: av.VideoFrame) -> bytes:
    gray = frame.reformat(
        width=config.MOTION_THUMBNAIL_WIDTH,
        height=config.MOTION_THUMBNAIL_HEIGHT,
        format="gray",
    )
    plane = gray.planes[0]
    raw = bytes(plane)
    stride = plane.line_size
    width = config.MOTION_THUMBNAIL_WIDTH
    return b"".join(
        raw[row * stride : row * stride + width]
        for row in range(config.MOTION_THUMBNAIL_HEIGHT)
    )


def scan_video(path: Path) -> VideoScan:
    hashes: list[str] = []
    motion: list[float | None] = []
    previous_sample: np.ndarray | None = None
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("source must contain exactly one video stream")
        stream = streams[0]
        for frame in container.decode(stream):
            packed = _packed_gray(frame)
            hashes.append(hashlib.sha256(packed).hexdigest())
            sampled = np.frombuffer(packed, dtype=np.uint8)[
                :: config.MOTION_SAMPLE_STEP
            ].astype(np.int16)
            if previous_sample is None:
                motion.append(None)
            else:
                motion.append(float(np.abs(previous_sample - sampled).mean()))
            previous_sample = sampled
        info = _stream_info(stream, len(hashes))
    if info.width != config.WIDTH or info.height != config.HEIGHT:
        raise ValueError("source resolution is outside the frozen Task 278 scope")
    if info.fps != Fraction(config.FPS, 1):
        raise ValueError("source FPS is outside the frozen Task 278 scope")
    return VideoScan(info, tuple(hashes), tuple(motion))


def decode_window(
    path: Path, start: int, frames: int
) -> tuple[MediaInfo, list[av.VideoFrame]]:
    if start < 0 or frames <= 0:
        raise ValueError("invalid decode window")
    selected: list[av.VideoFrame] = []
    decoded = 0
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("source must contain exactly one video stream")
        stream = streams[0]
        for index, frame in enumerate(container.decode(stream)):
            decoded += 1
            if start <= index < start + frames:
                selected.append(frame)
            if index >= start + frames - 1:
                break
        info = _stream_info(stream, decoded)
    if len(selected) != frames:
        raise ValueError("source ended before the complete 81-frame window")
    return MediaInfo(
        width=info.width,
        height=info.height,
        fps=info.fps,
        frames=frames,
        codec=info.codec,
        pixel_format=info.pixel_format,
    ), selected


def _copy_yuv420p(frame: av.VideoFrame, *, pts: int) -> av.VideoFrame:
    converted = frame.reformat(
        width=config.WIDTH,
        height=config.HEIGHT,
        format=config.OUTPUT_PIXEL_FORMAT,
    )
    clone = av.VideoFrame(config.WIDTH, config.HEIGHT, config.OUTPUT_PIXEL_FORMAT)
    for source_plane, destination_plane in zip(converted.planes, clone.planes):
        destination_plane.update(bytes(source_plane))
    clone.pts = pts
    clone.time_base = Fraction(1, config.FPS)
    return clone


def encode_video(
    path: Path,
    frames: Sequence[av.VideoFrame],
    *,
    intra_frames: Collection[int],
    qp: str = config.OUTPUT_QP,
    enforce_size: bool = True,
) -> MediaInfo:
    if len(frames) != config.WINDOW_FRAMES:
        raise ValueError("Task 278 encodes exactly 81 frames")
    forced_intra = frozenset(intra_frames)
    if not forced_intra or any(
        not 0 < index < config.WINDOW_FRAMES for index in forced_intra
    ):
        raise ValueError("forced intra frames must be interior to the Task 278 window")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(
        str(path), mode="w", format="mp4", options={"movflags": "+faststart"}
    ) as output:
        stream = output.add_stream(config.OUTPUT_CODEC, rate=config.FPS)
        stream.width = config.WIDTH
        stream.height = config.HEIGHT
        stream.pix_fmt = config.OUTPUT_PIXEL_FORMAT
        stream.gop_size = config.OUTPUT_GOP_SIZE
        stream.codec_context.max_b_frames = 0
        stream.options = {
            "qp": qp,
            "preset": config.OUTPUT_PRESET,
            "x264-params": (
                f"keyint={config.OUTPUT_GOP_SIZE}:min-keyint=1:scenecut=0:"
                "bframes=0:rc-lookahead=0:sync-lookahead=0:open-gop=0"
            ),
        }
        for index, frame in enumerate(frames):
            clone = _copy_yuv420p(frame, pts=index)
            if index in forced_intra:
                clone.pict_type = av.video.frame.PictureType.I
            for packet in stream.encode(clone):
                output.mux(packet)
        for packet in stream.encode():
            output.mux(packet)
    if enforce_size and path.stat().st_size > config.OUTPUT_MAX_BYTES:
        raise ValueError(
            "browser-ready output exceeds the frozen per-video size ceiling: "
            f"{path.stat().st_size} > {config.OUTPUT_MAX_BYTES}"
        )
    return probe_video(path)


def encode_video_pair(
    input_path: Path,
    input_frames: Sequence[av.VideoFrame],
    *,
    input_intra_frames: Collection[int],
    target_path: Path,
    target_frames: Sequence[av.VideoFrame],
    target_intra_frames: Collection[int],
) -> EncodedVideoPair:
    """Encode both roles at the first common QP that satisfies the size ceiling."""

    last_sizes: tuple[int, int] | None = None
    for qp in config.OUTPUT_QP_CANDIDATES:
        input_path.unlink(missing_ok=True)
        target_path.unlink(missing_ok=True)
        input_info = encode_video(
            input_path,
            input_frames,
            intra_frames=input_intra_frames,
            qp=qp,
            enforce_size=False,
        )
        target_info = encode_video(
            target_path,
            target_frames,
            intra_frames=target_intra_frames,
            qp=qp,
            enforce_size=False,
        )
        last_sizes = (input_path.stat().st_size, target_path.stat().st_size)
        if max(last_sizes) <= config.OUTPUT_MAX_BYTES:
            return EncodedVideoPair(
                input_info=input_info,
                target_info=target_info,
                qp=qp,
            )
    if last_sizes is None:  # pragma: no cover - frozen configuration is non-empty
        raise RuntimeError("Task 278 has no configured output QP candidates")
    raise SizeCeilingExceededError(
        input_bytes=last_sizes[0],
        target_bytes=last_sizes[1],
    )


def probe_video(path: Path) -> MediaInfo:
    count = 0
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("output must contain exactly one video stream")
        if list(container.streams.audio):
            raise ValueError("Task 278 output must not contain audio")
        stream = streams[0]
        for _frame in container.decode(stream):
            count += 1
        info = _stream_info(stream, count)
    return info


def _packed_yuv(frame: av.VideoFrame) -> bytes:
    converted = frame.reformat(
        width=config.WIDTH,
        height=config.HEIGHT,
        format=config.OUTPUT_PIXEL_FORMAT,
    )
    chunks = []
    for index, plane in enumerate(converted.planes):
        raw = bytes(plane)
        visible_width = config.WIDTH if index == 0 else config.WIDTH // 2
        visible_height = config.HEIGHT if index == 0 else config.HEIGHT // 2
        chunks.extend(
            raw[row * plane.line_size : row * plane.line_size + visible_width]
            for row in range(visible_height)
        )
    return b"".join(chunks)


def decoded_frame_hashes(path: Path) -> tuple[str, ...]:
    values: list[str] = []
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("expected one video stream")
        for frame in container.decode(streams[0]):
            values.append(hashlib.sha256(_packed_yuv(frame)).hexdigest())
    return tuple(values)


def decoded_frame_types(path: Path) -> tuple[str, ...]:
    values: list[str] = []
    with av.open(str(path)) as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("expected one video stream")
        for frame in container.decode(streams[0]):
            values.append(av.video.frame.PictureType(frame.pict_type).name)
    return tuple(values)


def validate_relationship(
    input_path: Path,
    target_path: Path,
    *,
    freeze_start: int,
    freeze_end: int,
) -> dict[str, object]:
    input_info = probe_video(input_path)
    target_info = probe_video(target_path)
    expected = MediaInfo(
        width=config.WIDTH,
        height=config.HEIGHT,
        fps=Fraction(config.FPS, 1),
        frames=config.WINDOW_FRAMES,
        codec="h264",
        pixel_format=config.OUTPUT_PIXEL_FORMAT,
    )
    for observed in (input_info, target_info):
        if (
            observed.width,
            observed.height,
            observed.fps,
            observed.frames,
            observed.codec,
            observed.pixel_format,
        ) != (
            expected.width,
            expected.height,
            expected.fps,
            expected.frames,
            expected.codec,
            expected.pixel_format,
        ):
            raise ValueError(f"output media violates the frozen contract: {observed}")
    if not 0 < freeze_start < freeze_end < config.WINDOW_FRAMES:
        raise ValueError("freeze interval must be interior")
    input_hashes = decoded_frame_hashes(input_path)
    target_hashes = decoded_frame_hashes(target_path)
    anchor = freeze_start - 1
    for role, path in (("Input", input_path), ("Target", target_path)):
        frame_types = decoded_frame_types(path)
        if len(frame_types) != config.WINDOW_FRAMES:
            raise ValueError(f"{role} frame-type census is incomplete")
        if any(frame_types[index] != "I" for index in (0, anchor, freeze_end)):
            raise ValueError(
                f"{role} is missing a required initial/anchor/freeze-end intra frame"
            )
        if role == "Input" and any(
            frame_types[index] != "I" for index in range(anchor, freeze_end + 1)
        ):
            raise ValueError("Input hold is not independently intra-decodable")
        if "B" in frame_types:
            raise ValueError(f"{role} unexpectedly contains B-frames")
    hold_hash = target_hashes[freeze_start - 1]
    changed: list[int] = []
    for index, (input_hash, target_hash) in enumerate(zip(input_hashes, target_hashes)):
        if freeze_start <= index < freeze_end:
            if input_hash != hold_hash:
                raise ValueError(f"Input freeze relationship mismatch at frame {index}")
            if input_hash != target_hash:
                changed.append(index)
        elif input_hash != target_hash:
            raise ValueError(f"unaffected frame changed at frame {index}")
    if changed != list(range(freeze_start, freeze_end)):
        raise ValueError("freeze interval did not change every intended position")
    if any(
        left == right
        for left, right in zip(
            target_hashes[freeze_start - 1 : freeze_end],
            target_hashes[freeze_start : freeze_end + 1],
        )
    ):
        raise ValueError("Target is naturally frozen across the synthetic interval")
    return {
        "result": "PASS",
        "frames": config.WINDOW_FRAMES,
        "freeze_start_frame": freeze_start,
        "freeze_end_frame_exclusive": freeze_end,
        "replaced_frames": freeze_end - freeze_start,
        "visible_held_run_frames": freeze_end - freeze_start + 1,
        "unaffected_frame_count": config.WINDOW_FRAMES - (freeze_end - freeze_start),
        "unaffected_decoded_frames_equal": True,
        "input_video_bytes": input_path.stat().st_size,
        "target_video_bytes": target_path.stat().st_size,
        "per_video_size_ceiling_bytes": config.OUTPUT_MAX_BYTES,
        "shared_intra_frames": [0, anchor, freeze_end],
        "input_intra_frames": list(range(anchor, freeze_end + 1)),
    }
