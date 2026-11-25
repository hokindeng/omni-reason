"""Complete source probing and deterministic Task 345 media encoding."""

from __future__ import annotations

import hashlib
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

from .config import DEFAULT_CONFIG, PipelineConfig
from .models import SourceVideo


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps_numerator: int
    fps_denominator: int
    num_frames: int
    duration_seconds: float
    codec_name: str
    pixel_format: str
    video_streams: int
    audio_streams: int

    @property
    def fps(self) -> float:
        return self.fps_numerator / self.fps_denominator

    def media_dict(self, file_name: str) -> dict[str, int | float | str]:
        return {
            "file": file_name,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


@dataclass(frozen=True)
class CadenceProbe:
    num_frames: int
    adjacent_pairs: int
    exact_changed_pairs: int
    exact_duplicate_pairs: int

    @property
    def exact_changed_ratio(self) -> float:
        return self.exact_changed_pairs / self.adjacent_pairs

    def to_dict(self) -> dict[str, int | float | bool]:
        return {
            "num_frames": self.num_frames,
            "adjacent_pairs": self.adjacent_pairs,
            "exact_changed_pairs": self.exact_changed_pairs,
            "exact_duplicate_pairs": self.exact_duplicate_pairs,
            "exact_changed_ratio": self.exact_changed_ratio,
            "contains_temporal_change": self.exact_changed_pairs > 0,
        }


def sha256_file(path: str | Path, *, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _av():
    try:
        import av
    except ImportError as error:
        raise RuntimeError("PyAV is required; install requirements.lock.txt") from error
    return av


def _rate(stream: object) -> Fraction:
    rate = getattr(stream, "average_rate", None) or getattr(stream, "base_rate", None)
    if rate is None:
        raise ValueError("video stream has no usable frame rate")
    return Fraction(rate.numerator, rate.denominator)


def probe_source(path: str | Path, *, relative_path: str | None = None) -> SourceVideo:
    """Hash and completely decode one source; packet metadata alone is insufficient."""
    av = _av()
    source = Path(path)
    if not source.is_file() or source.is_symlink() or source.stat().st_size <= 0:
        raise ValueError(f"source is missing, empty, or a symlink: {source}")
    rel = relative_path or f"Source_Quality_Videos/{source.name}"
    video_id = source.stem
    frame_count = 0
    previous_pts: int | None = None
    monotonic = True
    with av.open(str(source), mode="r") as container:
        video_streams = list(container.streams.video)
        if len(video_streams) != 1:
            raise ValueError("source must contain exactly one video stream")
        stream = video_streams[0]
        rate = _rate(stream)
        context = stream.codec_context
        for frame in container.decode(stream):
            if frame.pts is None:
                monotonic = False
            elif previous_pts is not None and frame.pts <= previous_pts:
                monotonic = False
            previous_pts = frame.pts
            frame_count += 1
        if frame_count <= 0:
            raise ValueError("source decoded zero frames")
        result = SourceVideo(
            video_id=video_id,
            relative_path=rel,
            size_bytes=source.stat().st_size,
            sha256=sha256_file(source),
            container_format=str(container.format.name),
            codec_name=str(context.name),
            pixel_format=str(context.format.name if context.format else ""),
            width=int(context.width),
            height=int(context.height),
            fps_numerator=rate.numerator,
            fps_denominator=rate.denominator,
            num_frames=frame_count,
            duration_seconds=frame_count / float(rate),
            audio_streams=len(container.streams.audio),
            complete_decode=True,
            pts_strictly_monotonic=monotonic,
        )
    result.validate()
    return result


def probe_output(path: str | Path) -> VideoProbe:
    av = _av()
    source = Path(path)
    count = 0
    with av.open(str(source), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("output must contain exactly one video stream")
        stream = streams[0]
        rate = _rate(stream)
        context = stream.codec_context
        for _ in container.decode(stream):
            count += 1
        if count <= 0:
            raise ValueError("output decoded zero frames")
        return VideoProbe(
            width=int(context.width), height=int(context.height),
            fps_numerator=rate.numerator, fps_denominator=rate.denominator,
            num_frames=count, duration_seconds=count / float(rate),
            codec_name=str(context.name),
            pixel_format=str(context.format.name if context.format else ""),
            video_streams=1, audio_streams=len(container.streams.audio),
        )


def probe_cadence(path: str | Path) -> CadenceProbe:
    """Measure exact decoded adjacent-frame changes without inferring motion quality."""
    av = _av()
    previous: bytes | None = None
    num_frames = 0
    changed = 0
    with av.open(str(path), mode="r") as container:
        streams = list(container.streams.video)
        if len(streams) != 1:
            raise ValueError("output must contain exactly one video stream")
        for frame in container.decode(streams[0]):
            converted = frame.reformat(format="yuv420p")
            frame_digest = hashlib.sha256()
            for plane in converted.planes:
                data = bytes(plane)
                for row in range(plane.height):
                    start = row * plane.line_size
                    frame_digest.update(data[start:start + plane.width])
            digest = frame_digest.digest()
            if previous is not None and digest != previous:
                changed += 1
            previous = digest
            num_frames += 1
    if num_frames < 2:
        raise ValueError("cadence audit requires at least two decoded frames")
    adjacent = num_frames - 1
    return CadenceProbe(
        num_frames=num_frames,
        adjacent_pairs=adjacent,
        exact_changed_pairs=changed,
        exact_duplicate_pairs=adjacent - changed,
    )


def output_frame_count(source: SourceVideo, output_fps: int) -> int:
    """Return the ceiling duration on the fixed output grid."""
    return (
        source.num_frames * output_fps * source.fps_denominator
        + source.fps_numerator - 1
    ) // source.fps_numerator


def _open_encoder(destination: Path, source: SourceVideo, config: PipelineConfig):
    av = _av()
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite encoded media: {destination}")
    container = av.open(
        str(destination), mode="w", format="mp4", options={"movflags": "+faststart"}
    )
    stream = container.add_stream(config.video_codec, rate=Fraction(config.output_fps, 1))
    stream.width = source.width
    stream.height = source.height
    stream.pix_fmt = config.video_pixel_format
    stream.codec_context.thread_count = config.video_threads
    stream.codec_context.options = {
        "crf": str(config.video_crf),
        "preset": config.video_preset,
        "threads": str(config.video_threads),
    }
    return container, stream


def _independent_yuv420p_frame(frame: object, *, width: int, height: int):
    """Copy visible pixels into a video-black-padded frame owned by one encoder."""
    av = _av()
    converted = frame.reformat(width=width, height=height, format="yuv420p")
    result = av.VideoFrame(width, height, "yuv420p")
    if len(converted.planes) != len(result.planes):
        raise ValueError("converted frame has an unexpected plane layout")
    for plane_index, (source_plane, destination_plane) in enumerate(
        zip(converted.planes, result.planes)
    ):
        if (
            source_plane.width != destination_plane.width
            or source_plane.height != destination_plane.height
        ):
            raise ValueError("converted frame plane geometry differs")
        source_bytes = bytes(source_plane)
        video_black = 16 if plane_index == 0 else 128
        destination_bytes = bytearray([video_black]) * destination_plane.buffer_size
        for row in range(destination_plane.height):
            source_start = row * source_plane.line_size
            destination_start = row * destination_plane.line_size
            destination_bytes[
                destination_start:destination_start + destination_plane.width
            ] = source_bytes[source_start:source_start + source_plane.width]
        destination_plane.update(destination_bytes)
    return result


def _source_frame_for_output(
    output_frame: int, *, source: SourceVideo, output_fps: int,
) -> int:
    return (
        output_frame * source.fps_numerator
        // (output_fps * source.fps_denominator)
    )


def _encode_role_in_fresh_process(
    source_path: str, destination: str, source: SourceVideo,
    output_start: int, output_stop: int, config: PipelineConfig,
) -> None:
    """Encode one role in a fresh interpreter with no prior codec allocation state."""
    av = _av()
    selected_source_frames = [
        _source_frame_for_output(
            output_frame, source=source, output_fps=config.output_fps,
        )
        for output_frame in range(output_start, output_stop)
    ]
    if (
        len(selected_source_frames) != len(set(selected_source_frames))
        or selected_source_frames != sorted(selected_source_frames)
        or not selected_source_frames
        or selected_source_frames[-1] >= source.num_frames
    ):
        raise ValueError("12 FPS grid does not map to distinct chronological source frames")
    output_container, output_stream = _open_encoder(Path(destination), source, config)
    decoded_count = 0
    output_count = 0
    next_selected = 0
    try:
        with av.open(source_path, mode="r") as source_container:
            streams = list(source_container.streams.video)
            if len(streams) != 1:
                raise ValueError("source media identity changed after inventory")
            streams[0].codec_context.thread_count = 1
            for index, decoded in enumerate(source_container.decode(streams[0])):
                decoded_count += 1
                if (
                    next_selected >= len(selected_source_frames)
                    or index != selected_source_frames[next_selected]
                ):
                    continue
                output_frame = _independent_yuv420p_frame(
                    decoded, width=source.width, height=source.height,
                )
                output_frame.pts = output_count
                output_frame.time_base = Fraction(1, config.output_fps)
                for packet in output_stream.encode(output_frame):
                    output_container.mux(packet)
                output_count += 1
                next_selected += 1
        for packet in output_stream.encode(None):
            output_container.mux(packet)
    finally:
        output_container.close()
    if (
        decoded_count != source.num_frames
        or next_selected != len(selected_source_frames)
        or output_count != len(selected_source_frames)
    ):
        raise ValueError("decoded frame count changed after inventory")


def encode_pair(
    source_path: str | Path, input_path: str | Path, target_path: str | Path,
    *, source: SourceVideo, start_frame: int, stop_frame_exclusive: int,
    config: PipelineConfig = DEFAULT_CONFIG,
) -> tuple[VideoProbe, VideoProbe]:
    """Sample genuine source frames to exact 12 FPS in role-isolated processes."""
    config.validate()
    input_destination, target_destination = Path(input_path), Path(target_path)
    expected_input_frames = output_frame_count(source, config.output_fps)
    if not 0 <= start_frame < stop_frame_exclusive <= expected_input_frames:
        raise ValueError("target frame bounds fall outside the 12 FPS source timeline")
    expected_target_frames = stop_frame_exclusive - start_frame

    process_context = multiprocessing.get_context("spawn")
    for destination, output_start, output_stop in (
        (input_destination, 0, expected_input_frames),
        (target_destination, start_frame, stop_frame_exclusive),
    ):
        with ProcessPoolExecutor(
            max_workers=1, mp_context=process_context,
        ) as executor:
            executor.submit(
                _encode_role_in_fresh_process,
                str(Path(source_path)),
                str(destination),
                source,
                output_start,
                output_stop,
                config,
            ).result()
    input_probe = probe_output(input_destination)
    target_probe = probe_output(target_destination)
    for role, probe, expected in (
        ("Input", input_probe, expected_input_frames),
        ("Target", target_probe, expected_target_frames),
    ):
        if (
            probe.codec_name != "h264"
            or probe.pixel_format != config.video_pixel_format
            or (probe.width, probe.height) != (source.width, source.height)
            or (probe.fps_numerator, probe.fps_denominator) != (config.output_fps, 1)
            or probe.num_frames != expected
            or probe.audio_streams != 0
        ):
            raise ValueError(f"{role} violates frozen media policy: {probe}")
    return input_probe, target_probe


class SourceResolver:
    """Resolve only inventory-bound local source bytes, once per process."""

    def __init__(self, raw_root: str | Path):
        self.raw_root = Path(raw_root).resolve()
        if not self.raw_root.is_dir():
            raise ValueError(f"Raw root does not exist: {self.raw_root}")
        self._verified: dict[str, Path] = {}

    def resolve(self, source: SourceVideo) -> Path:
        source.validate()
        if source.video_id in self._verified:
            return self._verified[source.video_id]
        path = (self.raw_root / source.relative_path).resolve()
        try:
            path.relative_to(self.raw_root)
        except ValueError as error:
            raise ValueError("source path escapes Raw root") from error
        if (
            not path.is_file() or path.is_symlink()
            or path.stat().st_size != source.size_bytes
            or sha256_file(path) != source.sha256
        ):
            raise ValueError(f"local source differs from frozen inventory: {source.video_id}")
        self._verified[source.video_id] = path
        return path
