"""Deterministic Pillow rasterization and pinned-FFmpeg video encoding."""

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

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from . import config
from .geometry import add, normalize, point_at, scale
from .models import Point, Scene, Target


@dataclass(frozen=True)
class RenderBundle:
    input_frames: tuple[Image.Image, ...]
    target_frames: tuple[Image.Image, ...]
    input_frame_sha256: str
    target_frame_sha256: str
    target_activation_frame: int | None
    changed_pixel_counts: tuple[int, ...]


def _pixel(point: Point) -> tuple[int, int]:
    return (math.floor(point.x + 0.5), math.floor(point.y + 0.5))


def _ellipse(center: Point, radius: float) -> tuple[int, int, int, int]:
    return (
        math.floor(center.x - radius + 0.5),
        math.floor(center.y - radius + 0.5),
        math.floor(center.x + radius + 0.5),
        math.floor(center.y + radius + 0.5),
    )


def _draw_target(draw: ImageDraw.ImageDraw, target: Target, *, active: bool) -> None:
    if active:
        draw.ellipse(_ellipse(target.center, target.radius + 4), fill=(37, 91, 55))
        draw.ellipse(
            _ellipse(target.center, target.radius),
            fill=config.COLORS["target_on"],
            outline=(210, 255, 218),
            width=2,
        )
        draw.ellipse(_ellipse(target.center, 3.0), fill=(239, 255, 241))
    else:
        draw.ellipse(
            _ellipse(target.center, target.radius + 2),
            fill=config.COLORS["field"],
            outline=config.COLORS["target_ring"],
            width=2,
        )
        draw.ellipse(
            _ellipse(target.center, target.radius - 3),
            outline=config.COLORS["target_off"],
            width=2,
        )


def _draw_emitter(
    draw: ImageDraw.ImageDraw, scene: Scene, *, indicator_on: bool
) -> None:
    origin = scene.emitter.origin
    direction = normalize(scene.emitter.direction)
    perpendicular = Point(-direction.y, direction.x)
    rear = add(origin, scale(direction, -17.0))
    left = add(rear, scale(perpendicular, 8.0))
    right = add(rear, scale(perpendicular, -8.0))
    draw.polygon(
        [_pixel(origin), _pixel(left), _pixel(right)],
        fill=config.COLORS["emitter"],
        outline=config.COLORS["emitter_dark"],
    )
    draw.ellipse(_ellipse(origin, 3.0), fill=(225, 230, 238))
    indicator = add(rear, scale(direction, 3.0))
    draw.ellipse(
        _ellipse(indicator, 4.0),
        fill=(
            config.COLORS["indicator_on"]
            if indicator_on
            else config.COLORS["indicator_off"]
        ),
        outline=(30, 33, 42),
        width=1,
    )


def render_base_frame(scene: Scene, frame_index: int) -> Image.Image:
    image = Image.new("RGB", (config.WIDTH, config.HEIGHT), config.COLORS["outside"])
    draw = ImageDraw.Draw(image)
    low = math.floor(config.FIELD_MIN + 0.5)
    high = math.floor(config.FIELD_MAX + 0.5)
    draw.rectangle((low, low, high, high), fill=config.COLORS["field"])
    for coordinate in range(low + 16, high, 24):
        draw.line(
            (coordinate, low + 1, coordinate, high - 1),
            fill=config.COLORS["grid"],
            width=1,
        )
        draw.line(
            (low + 1, coordinate, high - 1, coordinate),
            fill=config.COLORS["grid"],
            width=1,
        )
    draw.rectangle((low, low, high, high), outline=config.COLORS["border"], width=2)

    for absorber in scene.absorbers:
        box = (
            math.floor(absorber.minimum.x + 0.5),
            math.floor(absorber.minimum.y + 0.5),
            math.floor(absorber.maximum.x + 0.5),
            math.floor(absorber.maximum.y + 0.5),
        )
        draw.rectangle(
            box, fill=config.COLORS["absorber"], outline=(120, 111, 80), width=2
        )
        for x in range(box[0] + 4, box[2] - 1, 6):
            draw.line(
                (x, box[1] + 3, x, box[3] - 3),
                fill=config.COLORS["absorber_stripe"],
                width=2,
            )

    for mirror in scene.mirrors:
        endpoints = (_pixel(mirror.endpoint_a), _pixel(mirror.endpoint_b))
        draw.line(endpoints, fill=config.COLORS["mirror_back"], width=8)
        draw.line(endpoints, fill=config.COLORS["mirror_face"], width=3)
        draw.ellipse(
            _ellipse(mirror.endpoint_a, 2.0), fill=config.COLORS["mirror_face"]
        )
        draw.ellipse(
            _ellipse(mirror.endpoint_b, 2.0), fill=config.COLORS["mirror_face"]
        )

    _draw_target(draw, scene.target, active=False)
    _draw_emitter(draw, scene, indicator_on=frame_index >= config.EMITTER_ON_FRAME)
    return image


def _draw_visible_path(
    image: Image.Image, scene: Scene, visible_distance: float
) -> None:
    draw = ImageDraw.Draw(image)
    remaining = max(0.0, min(visible_distance, scene.solution.total_length))
    visible_lines: list[tuple[tuple[int, int], tuple[int, int]]] = []
    for segment in scene.solution.segments:
        if remaining <= 0.0:
            break
        distance = min(remaining, segment.length)
        endpoint = point_at(segment.start, segment.incoming_direction, distance)
        visible_lines.append((_pixel(segment.start), _pixel(endpoint)))
        remaining -= distance
        if distance < segment.length:
            break
    for start, end in visible_lines:
        draw.line((start, end), fill=config.COLORS["beam_outer"], width=6)
    for start, end in visible_lines:
        draw.line((start, end), fill=config.COLORS["beam_inner"], width=2)
    if visible_lines:
        draw.ellipse(_ellipse(scene.emitter.origin, 2.5), fill=(255, 246, 183))


def _frames_sha256(frames: Iterable[Image.Image]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.tobytes())
    return digest.hexdigest()


def _changed_pixel_count(first: Image.Image, second: Image.Image) -> int:
    difference = ImageChops.difference(first, second).convert("L")
    histogram = difference.histogram()
    return sum(histogram[1:])


def render_frames(scene: Scene) -> RenderBundle:
    inputs: list[Image.Image] = []
    targets: list[Image.Image] = []
    changed: list[int] = []
    activation_frame: int | None = None
    for frame_index in range(config.NUM_FRAMES):
        base = render_base_frame(scene, frame_index)
        target = base.copy()
        if frame_index >= config.EMITTER_ON_FRAME:
            visible_distance = config.BEAM_SPEED_PX_PER_FRAME * (
                frame_index - config.EMITTER_ON_FRAME + 1
            )
            _draw_visible_path(target, scene, visible_distance)
            if (
                scene.solution.hit_target
                and visible_distance >= scene.solution.total_length
            ):
                _draw_target(ImageDraw.Draw(target), scene.target, active=True)
                if activation_frame is None:
                    activation_frame = frame_index
        inputs.append(base)
        targets.append(target)
        changed.append(_changed_pixel_count(base, target))
    if any(changed[: config.EMITTER_ON_FRAME]):
        raise ValueError("Target changes before the emitter event")
    if not all(value > 0 for value in changed[config.EMITTER_ON_FRAME :]):
        raise ValueError("beam must remain visible from the emitter event onward")
    expected_activation = (
        config.EMITTER_ON_FRAME
        - 1
        + math.ceil(scene.solution.total_length / config.BEAM_SPEED_PX_PER_FRAME)
        if scene.solution.hit_target
        else None
    )
    if activation_frame != expected_activation:
        raise ValueError("target activation frame disagrees with constant-speed travel")
    return RenderBundle(
        input_frames=tuple(inputs),
        target_frames=tuple(targets),
        input_frame_sha256=_frames_sha256(inputs),
        target_frame_sha256=_frames_sha256(targets),
        target_activation_frame=activation_frame,
        changed_pixel_counts=tuple(changed),
    )


def ffmpeg_executable() -> str:
    explicit = os.environ.get("TASK306_FFMPEG_BIN")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise RuntimeError("TASK306_FFMPEG_BIN does not name a file")
        return str(path)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        system = shutil.which("ffmpeg")
        if system:
            return system
    raise RuntimeError("pinned imageio-ffmpeg or TASK306_FFMPEG_BIN is required")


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
        raise RuntimeError(
            "formal imageio-ffmpeg binary hash does not match the frozen lock"
        )
    first_line = subprocess.run(
        [str(binary), "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    ).stdout.splitlines()[0]
    if "7.0.2-static" not in first_line:
        raise RuntimeError("formal FFmpeg runtime string drift")
    return {
        **observed,
        "ffmpeg": config.FFMPEG_VERSION,
        "ffmpeg_sha256": binary_sha256,
        "base_image": config.BASE_IMAGE,
    }


def encode_frames(frames: Sequence[Image.Image], output_path: Path) -> None:
    if len(frames) != config.NUM_FRAMES:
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
        str(config.X264_CRF),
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


def decode_frames(path: Path) -> tuple[Image.Image, ...]:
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
    expected = frame_size * config.NUM_FRAMES
    if len(result.stdout) != expected:
        raise ValueError(
            f"{path}: decoded {len(result.stdout)} bytes, expected {expected}"
        )
    return tuple(
        Image.frombytes(
            "RGB",
            (config.WIDTH, config.HEIGHT),
            result.stdout[index * frame_size : (index + 1) * frame_size],
        )
        for index in range(config.NUM_FRAMES)
    )


def _psnr(expected: Image.Image, observed: Image.Image) -> float:
    difference = ImageChops.difference(expected, observed)
    histogram = difference.histogram()
    squared = sum((index % 256) ** 2 * count for index, count in enumerate(histogram))
    mse = squared / float(config.WIDTH * config.HEIGHT * 3)
    return math.inf if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _outside_mean_abs(
    expected_input: Image.Image,
    expected_target: Image.Image,
    decoded_input: Image.Image,
    decoded_target: Image.Image,
) -> float:
    allowed = ImageChops.difference(expected_input, expected_target).convert("L")
    allowed = allowed.point(lambda value: 255 if value else 0)
    allowed = allowed.filter(ImageFilter.MaxFilter(config.PRESERVATION_MASK_DILATION))
    outside = ImageChops.invert(allowed)
    decoded_difference = ImageChops.difference(decoded_input, decoded_target)
    histogram = decoded_difference.histogram(mask=outside)
    selected_pixels = float(sum(outside.histogram()[1:]))
    if selected_pixels <= 0:
        return 0.0
    return sum((index % 256) * count for index, count in enumerate(histogram)) / (
        selected_pixels * 3.0
    )


def verify_decoded_media(
    sample_root: Path, rendered: RenderBundle
) -> dict[str, object]:
    decoded_input = decode_frames(sample_root / "input_video.mp4")
    decoded_target = decode_frames(sample_root / "target_video.mp4")
    input_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(rendered.input_frames, decoded_input, strict=True)
    ]
    target_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(
            rendered.target_frames, decoded_target, strict=True
        )
    ]
    outside = [
        _outside_mean_abs(
            expected_input, expected_target, observed_input, observed_target
        )
        for expected_input, expected_target, observed_input, observed_target in zip(
            rendered.input_frames,
            rendered.target_frames,
            decoded_input,
            decoded_target,
            strict=True,
        )
    ]
    minimum_psnr = min(input_psnr + target_psnr)
    maximum_outside = max(outside)
    if minimum_psnr < config.MIN_DECODED_PSNR_DB:
        raise ValueError(
            f"decoded PSNR {minimum_psnr:.3f} is below {config.MIN_DECODED_PSNR_DB}"
        )
    if maximum_outside > config.MAX_DECODED_OUTSIDE_MEAN_ABS:
        raise ValueError(
            f"decoded outside-overlay difference {maximum_outside:.3f} exceeds "
            f"{config.MAX_DECODED_OUTSIDE_MEAN_ABS}"
        )
    return {
        "complete_decode": True,
        "minimum_input_psnr_db": round(min(input_psnr), 6),
        "minimum_target_psnr_db": round(min(target_psnr), 6),
        "maximum_outside_overlay_mean_abs": round(maximum_outside, 6),
    }
