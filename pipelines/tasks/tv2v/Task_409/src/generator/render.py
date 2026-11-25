"""Deterministic Pillow rendering and pinned-FFmpeg media checks for Task_409."""

from __future__ import annotations

import hashlib
import math
import os
import platform
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw

from . import config
from .models import BranchGeometry, FrameState, Scenario
from .physics import center_at, width_at


@dataclass(frozen=True)
class RenderBundle:
    input_frames: tuple[Image.Image, ...]
    target_frames: tuple[Image.Image, ...]
    input_frame_sha256: str
    target_frame_sha256: str
    final_static_frame_sha256: str
    spill_frames: tuple[int, ...]


def _integer(value: float) -> int:
    return math.floor(value + 0.5)


def _point(x: float, y: float) -> tuple[int, int]:
    return (_integer(x), _integer(y))


def _ellipse(
    center_x: float, center_y: float, radius: float
) -> tuple[int, int, int, int]:
    return (
        _integer(center_x - radius),
        _integer(center_y - radius),
        _integer(center_x + radius),
        _integer(center_y + radius),
    )


def _boundary_point(
    branch: BranchGeometry, height: float, side: float
) -> tuple[int, int]:
    center = center_at(branch, height)
    x = center + side * width_at(branch, height) * 0.5
    return _point(x, config.FLOOR_Y - height)


def _height_steps(maximum: float) -> list[float]:
    steps = max(2, math.ceil(maximum / 3.0))
    return [maximum * index / steps for index in range(steps + 1)]


def _branch_polygon(
    branch: BranchGeometry, maximum_height: float
) -> list[tuple[int, int]]:
    bounded = min(branch.rim_height, max(0.0, maximum_height))
    heights = _height_steps(bounded)
    left = [_boundary_point(branch, height, -1.0) for height in heights]
    right = [
        _boundary_point(branch, height, 1.0) for height in reversed(heights)
    ]
    return left + right


def _wall_points(
    branch: BranchGeometry, side: float
) -> list[tuple[int, int]]:
    return [
        _boundary_point(branch, height, side)
        for height in _height_steps(branch.rim_height)
    ]


def _frames_sha256(frames: Iterable[Image.Image]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.tobytes())
    return digest.hexdigest()


def _draw_background(draw: ImageDraw.ImageDraw) -> None:
    draw.rectangle(
        (12, 16, config.WIDTH - 13, config.HEIGHT - 13),
        fill=config.COLORS["panel"],
        outline=config.COLORS["glass_shadow"],
        width=2,
    )
    for y in range(44, config.CONNECTOR_BOTTOM_Y, 24):
        draw.line(
            (20, y, config.WIDTH - 21, y),
            fill=config.COLORS["grid"],
            width=1,
        )
    for x in range(28, config.WIDTH - 20, 36):
        draw.line(
            (x, 25, x, config.CONNECTOR_BOTTOM_Y),
            fill=config.COLORS["grid"],
            width=1,
        )


def _draw_connector(
    draw: ImageDraw.ImageDraw, scenario: Scenario, state: FrameState
) -> None:
    left_branch = scenario.branches[0]
    right_branch = scenario.branches[-1]
    left = _integer(center_at(left_branch, 0.0) - width_at(left_branch, 0.0) / 2)
    right = _integer(center_at(right_branch, 0.0) + width_at(right_branch, 0.0) / 2)
    outer = (
        left,
        config.CONNECTOR_TOP_Y - 2,
        right,
        config.CONNECTOR_BOTTOM_Y + 2,
    )
    inner = (
        left + config.WALL_WIDTH,
        config.CONNECTOR_TOP_Y + 1,
        right - config.WALL_WIDTH,
        config.CONNECTOR_BOTTOM_Y - 1,
    )
    draw.rectangle(outer, fill=config.COLORS["glass_shadow"])
    draw.rectangle(inner, fill=config.COLORS["panel"])
    if state.retained_volume > config.VOLUME_TOLERANCE:
        draw.rectangle(inner, fill=config.COLORS["water_dark"])
        draw.line(
            (inner[0], inner[1], inner[2], inner[1]),
            fill=config.COLORS["water_surface"],
            width=1,
        )


def _draw_liquid(
    draw: ImageDraw.ImageDraw,
    branch: BranchGeometry,
    height: float,
) -> None:
    if height <= config.HEIGHT_TOLERANCE:
        return
    polygon = _branch_polygon(branch, height)
    draw.polygon(polygon, fill=config.COLORS["water"])
    left = _boundary_point(branch, height, -1.0)
    right = _boundary_point(branch, height, 1.0)
    draw.line((left, right), fill=config.COLORS["water_surface"], width=3)
    inset_left = (left[0] + 3, left[1] + 2)
    inset_right = (max(inset_left[0], right[0] - 3), right[1] + 2)
    draw.line((inset_left, inset_right), fill=config.COLORS["water_glint"], width=1)


def _draw_glass(draw: ImageDraw.ImageDraw, branch: BranchGeometry) -> None:
    left = _wall_points(branch, -1.0)
    right = _wall_points(branch, 1.0)
    for points in (left, right):
        draw.line(points, fill=config.COLORS["glass_shadow"], width=7, joint="curve")
        draw.line(points, fill=config.COLORS["glass"], width=3, joint="curve")
        draw.line(points, fill=config.COLORS["glass_highlight"], width=1)
    left_top = left[-1]
    right_top = right[-1]
    draw.line(
        (left_top[0] - 4, left_top[1], left_top[0] + 3, left_top[1]),
        fill=config.COLORS["glass_highlight"],
        width=3,
    )
    draw.line(
        (right_top[0] - 3, right_top[1], right_top[0] + 4, right_top[1]),
        fill=config.COLORS["glass_highlight"],
        width=3,
    )


def _draw_flow_markers(
    draw: ImageDraw.ImageDraw, scenario: Scenario, state: FrameState
) -> None:
    spread = max(state.branch_heights) - min(state.branch_heights)
    if (
        state.retained_volume <= config.VOLUME_TOLERANCE
        or (not state.pouring and spread < 1.0)
    ):
        return
    source_x = scenario.branches[scenario.pour_branch_index].center_x
    marker_y = (config.CONNECTOR_TOP_Y + config.CONNECTOR_BOTTOM_Y) * 0.5
    destinations = [
        branch.center_x
        for branch in scenario.branches
        if branch.branch_index != scenario.pour_branch_index
    ]
    for destination_index, destination_x in enumerate(destinations):
        direction = 1.0 if destination_x > source_x else -1.0
        distance = abs(destination_x - source_x)
        if distance < 8.0:
            continue
        phase = (state.frame_index * 5 + destination_index * 11) % 24
        for offset in range(phase, _integer(distance), 24):
            x = source_x + direction * offset
            draw.ellipse(
                _ellipse(x, marker_y, 2.0),
                fill=config.COLORS["flow_marker"],
            )


def _draw_pipe_and_pour(
    draw: ImageDraw.ImageDraw, scenario: Scenario, state: FrameState
) -> None:
    pipe_x = _integer(state.pipe_x)
    edge_x = config.WIDTH - 2 if scenario.pipe_start_x > config.WIDTH / 2 else 2
    draw.line(
        (edge_x, 31, pipe_x, 31),
        fill=config.COLORS["pipe_dark"],
        width=13,
    )
    draw.line(
        (edge_x, 31, pipe_x, 31),
        fill=config.COLORS["pipe"],
        width=8,
    )
    draw.line(
        (pipe_x, 28, pipe_x, 57),
        fill=config.COLORS["pipe_dark"],
        width=13,
    )
    draw.line(
        (pipe_x, 28, pipe_x, 57),
        fill=config.COLORS["pipe"],
        width=8,
    )
    draw.rectangle(
        (pipe_x - 7, 54, pipe_x + 7, 62),
        fill=config.COLORS["nozzle"],
        outline=config.COLORS["pipe_dark"],
        width=2,
    )
    if not state.pouring:
        return
    surface_y = config.FLOOR_Y - state.branch_heights[scenario.pour_branch_index]
    stream_top = 63
    stream_bottom = max(stream_top + 2, _integer(surface_y) - 2)
    draw.line(
        (pipe_x, stream_top, pipe_x, stream_bottom),
        fill=config.COLORS["water_dark"],
        width=5,
    )
    draw.line(
        (pipe_x, stream_top, pipe_x, stream_bottom),
        fill=config.COLORS["water_glint"],
        width=2,
    )
    span = max(1, stream_bottom - stream_top)
    for drop_index in range(2):
        y = stream_top + (state.frame_index * 7 + drop_index * 19) % span
        draw.ellipse(
            _ellipse(pipe_x + (-2 if drop_index == 0 else 2), y, 1.5),
            fill=config.COLORS["water_surface"],
        )


def _draw_spill(
    draw: ImageDraw.ImageDraw, scenario: Scenario, state: FrameState
) -> None:
    if not state.spill_active or scenario.spill_branch_index is None:
        return
    branch = scenario.branches[scenario.spill_branch_index]
    direction = -1.0 if branch.center_x < config.WIDTH / 2 else 1.0
    lip = _boundary_point(branch, branch.rim_height, direction)
    points = [
        lip,
        _point(lip[0] + direction * 8.0, lip[1] + 5.0),
        _point(lip[0] + direction * 13.0, lip[1] + 24.0),
    ]
    draw.line(points, fill=config.COLORS["spill"], width=5, joint="curve")
    draw.line(points, fill=config.COLORS["water_glint"], width=2, joint="curve")
    for drop_index in range(3):
        offset = (state.frame_index * 7 + drop_index * 13) % 34
        x = lip[0] + direction * (13.0 + drop_index * 2.0)
        y = lip[1] + 25.0 + offset
        draw.ellipse(_ellipse(x, y, 2.0), fill=config.COLORS["spill"])


def render_frame(scenario: Scenario, state: FrameState) -> Image.Image:
    image = Image.new(
        "RGB", (config.WIDTH, config.HEIGHT), config.COLORS["background"]
    )
    draw = ImageDraw.Draw(image)
    _draw_background(draw)
    _draw_connector(draw, scenario, state)
    for branch, height in zip(
        scenario.branches, state.branch_heights, strict=True
    ):
        _draw_liquid(draw, branch, height)
    _draw_flow_markers(draw, scenario, state)
    for branch in scenario.branches:
        _draw_glass(draw, branch)
    _draw_spill(draw, scenario, state)
    _draw_pipe_and_pour(draw, scenario, state)
    return image


def render_frames(scenario: Scenario) -> RenderBundle:
    frames = tuple(render_frame(scenario, state) for state in scenario.trajectory)
    inputs = frames[: config.INPUT_FRAMES]
    targets = frames[config.INPUT_FRAMES :]
    if len(inputs) != config.INPUT_FRAMES or len(targets) != config.TARGET_FRAMES:
        raise ValueError("rendered temporal split drift")
    final_static = targets[-10:]
    if any(frame.tobytes() != final_static[0].tobytes() for frame in final_static[1:]):
        raise ValueError("final ten rendered frames are not pixel-identical")
    spill_frames = tuple(
        state.frame_index for state in scenario.trajectory if state.spill_active
    )
    if bool(spill_frames) != (scenario.outcome == "overflow"):
        raise ValueError("rendered spill cue disagrees with scenario outcome")
    return RenderBundle(
        input_frames=inputs,
        target_frames=targets,
        input_frame_sha256=_frames_sha256(inputs),
        target_frame_sha256=_frames_sha256(targets),
        final_static_frame_sha256=hashlib.sha256(
            final_static[0].tobytes()
        ).hexdigest(),
        spill_frames=spill_frames,
    )


def ffmpeg_executable() -> str:
    explicit = os.environ.get("TASK409_FFMPEG_BIN")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise RuntimeError("TASK409_FFMPEG_BIN does not name a file")
        return str(path)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        system = shutil.which("ffmpeg")
        if system:
            return system
    raise RuntimeError("pinned imageio-ffmpeg or TASK409_FFMPEG_BIN is required")


def verify_locked_runtime() -> dict[str, str]:
    """Require the exact linux/amd64 runtime used for formal D3 generation."""

    import imageio_ffmpeg
    import PIL

    observed = {
        "python": platform.python_version(),
        "system": platform.system(),
        "machine": platform.machine(),
        "pillow": PIL.__version__,
        "imageio_ffmpeg": imageio_ffmpeg.__version__,
    }
    expected = {
        "python": config.PYTHON_VERSION,
        "system": "Linux",
        "machine": "x86_64",
        "pillow": config.PILLOW_VERSION,
        "imageio_ffmpeg": config.IMAGEIO_FFMPEG_VERSION,
    }
    if observed != expected:
        raise RuntimeError(
            f"formal runtime lock mismatch: expected {expected}, observed {observed}"
        )
    binary = Path(ffmpeg_executable())
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    if binary_sha256 != config.FFMPEG_LINUX_AMD64_SHA256:
        raise RuntimeError("formal imageio-ffmpeg binary hash differs from lock")
    first_line = subprocess.run(
        [str(binary), "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]
    if config.FFMPEG_VERSION not in first_line:
        raise RuntimeError("formal FFmpeg runtime string drift")
    return {
        **observed,
        "ffmpeg": config.FFMPEG_VERSION,
        "ffmpeg_sha256": binary_sha256,
        "base_image": config.BASE_IMAGE,
    }


def encode_frames(
    frames: Sequence[Image.Image], output_path: Path, *, expected_count: int
) -> None:
    if len(frames) != expected_count:
        raise ValueError("encoder received the wrong frame count")
    payload = b"".join(frame.tobytes() for frame in frames)
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s:v",
        f"{config.WIDTH}x{config.HEIGHT}",
        "-r",
        str(config.FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-tune",
        "animation",
        "-crf",
        "12",
        "-pix_fmt",
        "yuv420p",
        "-g",
        "1",
        "-keyint_min",
        "1",
        "-sc_threshold",
        "0",
        "-bf",
        "0",
        "-threads",
        "1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-y",
        str(output_path),
    ]
    subprocess.run(command, input=payload, check=True, capture_output=True)


def decode_frames(path: Path, *, expected_count: int) -> tuple[Image.Image, ...]:
    command = [
        ffmpeg_executable(),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    result = subprocess.run(command, check=True, capture_output=True)
    frame_size = config.WIDTH * config.HEIGHT * 3
    expected_bytes = frame_size * expected_count
    if len(result.stdout) != expected_bytes:
        raise ValueError(
            f"{path}: decoded {len(result.stdout)} bytes, expected {expected_bytes}"
        )
    return tuple(
        Image.frombytes(
            "RGB",
            (config.WIDTH, config.HEIGHT),
            result.stdout[index * frame_size : (index + 1) * frame_size],
        )
        for index in range(expected_count)
    )


def _psnr(expected: Image.Image, observed: Image.Image) -> float:
    difference = ImageChops.difference(expected, observed)
    histogram = difference.histogram()
    squared = sum((index % 256) ** 2 * count for index, count in enumerate(histogram))
    mse = squared / float(config.WIDTH * config.HEIGHT * 3)
    return math.inf if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)


def verify_decoded_media(
    sample_root: Path, rendered: RenderBundle
) -> dict[str, object]:
    decoded_input = decode_frames(
        sample_root / "input_video.mp4", expected_count=config.INPUT_FRAMES
    )
    decoded_target = decode_frames(
        sample_root / "target_video.mp4", expected_count=config.TARGET_FRAMES
    )
    input_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(
            rendered.input_frames, decoded_input, strict=True
        )
    ]
    target_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(
            rendered.target_frames, decoded_target, strict=True
        )
    ]
    minimum_psnr = min(input_psnr + target_psnr)
    if minimum_psnr < config.MIN_DECODED_PSNR_DB:
        raise ValueError(
            f"decoded PSNR {minimum_psnr:.3f} is below {config.MIN_DECODED_PSNR_DB}"
        )
    final_frames = decoded_target[-10:]
    decoded_static_means: list[float] = []
    for frame in final_frames[1:]:
        histogram = ImageChops.difference(final_frames[0], frame).histogram()
        decoded_static_means.append(
            sum((index % 256) * count for index, count in enumerate(histogram))
            / float(config.WIDTH * config.HEIGHT * 3)
        )
    maximum_static_mean = max(decoded_static_means, default=0.0)
    if maximum_static_mean > config.MAX_DECODED_FINAL_STATIC_MEAN_ABS:
        raise ValueError(
            "decoded final static-frame drift "
            f"{maximum_static_mean:.6f} exceeds "
            f"{config.MAX_DECODED_FINAL_STATIC_MEAN_ABS}"
        )
    return {
        "complete_decode": True,
        "input_frame_count": len(decoded_input),
        "target_frame_count": len(decoded_target),
        "minimum_input_psnr_db": round(min(input_psnr), 6),
        "minimum_target_psnr_db": round(min(target_psnr), 6),
        "decoded_final_static_frames": len(final_frames),
        "maximum_decoded_final_static_mean_abs": round(maximum_static_mean, 6),
    }
