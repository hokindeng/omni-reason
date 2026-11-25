"""Deterministic analytical 3D rasterization and video encoding for Task_618."""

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

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from . import config
from .geometry import Vec3, bbox, intersection_ratio, polygon_area, rotate_z
from .models import Scene


BOX_EDGES = (
    (0, 1),
    (1, 2),
    (2, 3),
    (3, 0),
    (4, 5),
    (5, 6),
    (6, 7),
    (7, 4),
    (0, 4),
    (1, 5),
    (2, 6),
    (3, 7),
)
FACES = (
    ((0, 1, 2, 3), 0.68),
    ((4, 7, 6, 5), 1.18),
    ((0, 4, 5, 1), 0.94),
    ((1, 5, 6, 2), 0.78),
    ((2, 6, 7, 3), 0.64),
    ((3, 7, 4, 0), 0.86),
)


@dataclass(frozen=True)
class RenderBundle:
    input_frames: tuple[Image.Image, ...]
    target_frames: tuple[Image.Image, ...]
    input_frame_sha256: str
    target_frame_sha256: str
    measurement_states: tuple[str, ...]
    marker_area_px: tuple[float, ...]
    product_occlusion_ratio: tuple[float, ...]
    changed_pixel_counts: tuple[int, ...]


def _round_point(point: tuple[float, float]) -> tuple[int, int]:
    return (math.floor(point[0] + 0.5), math.floor(point[1] + 0.5))


def _shade(color: tuple[int, int, int], multiplier: float) -> tuple[int, int, int]:
    return tuple(max(0, min(255, math.floor(channel * multiplier + 0.5))) for channel in color)


def _project(scene: Scene, points: Iterable[Vec3]) -> list[tuple[float, float, float]]:
    return [scene.camera.project(point) for point in points]


def _draw_background(image: Image.Image) -> None:
    draw = ImageDraw.Draw(image)
    for y in range(config.HEIGHT):
        fraction = y / float(config.HEIGHT - 1)
        if fraction < 0.58:
            local = fraction / 0.58
            color = (
                math.floor(241 - 22 * local),
                math.floor(244 - 20 * local),
                math.floor(249 - 15 * local),
            )
        else:
            local = (fraction - 0.58) / 0.42
            color = (
                math.floor(218 - 38 * local),
                math.floor(224 - 34 * local),
                math.floor(232 - 30 * local),
            )
        draw.line((0, y, config.WIDTH, y), fill=color)
    draw.line((0, 297, config.WIDTH, 297), fill=(175, 184, 197), width=2)


def _draw_ground_grid(image: Image.Image, scene: Scene) -> None:
    draw = ImageDraw.Draw(image)
    for coordinate in range(-50, 51, 10):
        for first, second in (
            (Vec3(float(coordinate), -42.0, 0.0), Vec3(float(coordinate), 42.0, 0.0)),
            (Vec3(-50.0, float(coordinate), 0.0), Vec3(50.0, float(coordinate), 0.0)),
        ):
            projected = _project(scene, (first, second))
            points = [_round_point((item[0], item[1])) for item in projected]
            draw.line(points, fill=(196, 204, 214), width=1)


def _draw_turntable(image: Image.Image, scene: Scene) -> None:
    radius = max(scene.product.width_cm, scene.product.depth_cm) * 0.68 + 7.0
    local = [
        Vec3(radius * math.cos(index * 2.0 * math.pi / 48.0), radius * math.sin(index * 2.0 * math.pi / 48.0), 0.02)
        for index in range(48)
    ]
    projected = _project(scene, local)
    points = [_round_point((item[0], item[1])) for item in projected]
    draw = ImageDraw.Draw(image)
    draw.polygon(points, fill=(208, 213, 219), outline=(125, 134, 146))
    inner = [
        Vec3(radius * 0.82 * math.cos(index * 2.0 * math.pi / 48.0), radius * 0.82 * math.sin(index * 2.0 * math.pi / 48.0), 0.04)
        for index in range(48)
    ]
    inner_points = [_round_point((item[0], item[1])) for item in _project(scene, inner)]
    draw.line(inner_points + [inner_points[0]], fill=(165, 173, 183), width=2)


def _marker_local_point(scene: Scene, x_fraction: float, y_fraction: float) -> Vec3:
    half = config.MARKER_SIZE_CM / 2.0
    return Vec3(
        scene.marker_center_local.x + (x_fraction * 2.0 - 1.0) * half,
        scene.marker_center_local.y + (y_fraction * 2.0 - 1.0) * half,
        0.06,
    )


def _draw_marker(image: Image.Image, scene: Scene, frame_index: int) -> float:
    if scene.scenario == "marker_dropout" and 16 <= frame_index <= 27:
        return 0.0
    angle = scene.angle_radians(frame_index)
    draw = ImageDraw.Draw(image)
    grid_size = 6
    for row in range(grid_size):
        for column in range(grid_size):
            corners = (
                _marker_local_point(scene, column / grid_size, row / grid_size),
                _marker_local_point(scene, (column + 1) / grid_size, row / grid_size),
                _marker_local_point(scene, (column + 1) / grid_size, (row + 1) / grid_size),
                _marker_local_point(scene, column / grid_size, (row + 1) / grid_size),
            )
            world = [rotate_z(point, angle) for point in corners]
            projected = _project(scene, world)
            points = [_round_point((item[0], item[1])) for item in projected]
            color = (22, 25, 30) if (row + column) % 2 == 0 else (246, 246, 242)
            draw.polygon(points, fill=color)
    marker_world = [rotate_z(point, angle) for point in (
        _marker_local_point(scene, 0.0, 0.0),
        _marker_local_point(scene, 1.0, 0.0),
        _marker_local_point(scene, 1.0, 1.0),
        _marker_local_point(scene, 0.0, 1.0),
    )]
    projected = _project(scene, marker_world)
    polygon = [(item[0], item[1]) for item in projected]
    draw.line([_round_point(point) for point in polygon] + [_round_point(polygon[0])], fill=(28, 30, 34), width=2)
    center = (
        sum(point[0] for point in polygon) / 4.0,
        sum(point[1] for point in polygon) / 4.0,
    )
    font = ImageFont.load_default(size=12)
    text_box = draw.textbbox((0, 0), "5 CM", font=font)
    draw.rectangle(
        (
            math.floor(center[0] - (text_box[2] - text_box[0]) / 2 - 2),
            math.floor(center[1] - (text_box[3] - text_box[1]) / 2 - 1),
            math.floor(center[0] + (text_box[2] - text_box[0]) / 2 + 2),
            math.floor(center[1] + (text_box[3] - text_box[1]) / 2 + 1),
        ),
        fill=(245, 245, 239),
    )
    draw.text(center, "5 CM", font=font, fill=(15, 18, 22), anchor="mm")
    return polygon_area(polygon)


def _draw_product(image: Image.Image, scene: Scene, frame_index: int) -> tuple[float, float, float, float]:
    corners = scene.product_corners(frame_index)
    projected = _project(scene, corners)
    screen = [(item[0], item[1]) for item in projected]
    face_rows: list[tuple[float, tuple[int, ...], float]] = []
    for indices, multiplier in FACES:
        depth = sum(projected[index][2] for index in indices) / len(indices)
        face_rows.append((depth, indices, multiplier))
    draw = ImageDraw.Draw(image)
    for _depth, indices, multiplier in sorted(face_rows, reverse=True):
        points = [_round_point(screen[index]) for index in indices]
        draw.polygon(
            points,
            fill=_shade(scene.product.color, multiplier),
            outline=_shade(scene.product.accent, 0.72),
        )

    top_center_local = Vec3(0.0, -scene.product.depth_cm / 2.0 - 0.02, scene.product.height_cm * 0.67)
    top_center_world = scene.transform_local(top_center_local, frame_index)
    label_x, label_y, _ = scene.camera.project(top_center_world)
    font = ImageFont.load_default(size=18)
    text_box = draw.textbbox((0, 0), scene.product.label, font=font)
    text_width = text_box[2] - text_box[0]
    text_height = text_box[3] - text_box[1]
    draw.rounded_rectangle(
        (
            math.floor(label_x - text_width / 2 - 6),
            math.floor(label_y - text_height / 2 - 4),
            math.floor(label_x + text_width / 2 + 6),
            math.floor(label_y + text_height / 2 + 4),
        ),
        radius=3,
        fill=scene.product.accent,
    )
    draw.text((label_x, label_y), scene.product.label, font=font, fill=(29, 32, 38), anchor="mm")
    return bbox(screen)


def _occluder_box(
    scene: Scene,
    frame_index: int,
    product_box: tuple[float, float, float, float],
) -> tuple[float, float, float, float] | None:
    if scene.scenario != "product_severe_occlusion" or not 16 <= frame_index <= 31:
        return None
    width = (product_box[2] - product_box[0]) * 0.69
    height = (product_box[3] - product_box[1]) * 1.08
    center_x = (product_box[0] + product_box[2]) / 2.0
    center_y = (product_box[1] + product_box[3]) / 2.0
    return (
        center_x - width / 2.0,
        center_y - height / 2.0,
        center_x + width / 2.0,
        center_y + height / 2.0,
    )


def _draw_occluder(image: Image.Image, box: tuple[float, float, float, float]) -> None:
    integer = tuple(math.floor(value + 0.5) for value in box)
    width = integer[2] - integer[0] + 1
    height = integer[3] - integer[1] + 1
    patch = Image.new("RGB", (width, height), (113, 98, 85))
    draw = ImageDraw.Draw(patch)
    for offset in range(-100, 220, 18):
        draw.line(
            (offset, 0, offset + 80, height - 1),
            fill=(139, 123, 107),
            width=3,
        )
    font = ImageFont.load_default(size=15)
    draw.text(
        (width / 2.0, height / 2.0),
        "FOREGROUND",
        font=font,
        fill=(236, 229, 217),
        anchor="mm",
    )
    mask = Image.new("L", (width, height), 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, width - 1, height - 1),
        radius=12,
        fill=255,
    )
    image.paste(patch, (integer[0], integer[1]), mask)
    ImageDraw.Draw(image).rounded_rectangle(
        integer,
        radius=12,
        outline=(72, 61, 52),
        width=3,
    )


def _draw_label(
    image: Image.Image,
    point: tuple[float, float],
    text: str,
    color: tuple[int, int, int],
) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.load_default(size=16)
    box = draw.textbbox((0, 0), text, font=font)
    width = box[2] - box[0]
    height = box[3] - box[1]
    x = max(width / 2 + 5, min(config.WIDTH - width / 2 - 5, point[0]))
    y = max(height / 2 + 5, min(config.HEIGHT - height / 2 - 5, point[1]))
    draw.rounded_rectangle(
        (x - width / 2 - 5, y - height / 2 - 3, x + width / 2 + 5, y + height / 2 + 3),
        radius=4,
        fill=(17, 22, 30, 218),
        outline=(*color, 245),
        width=2,
    )
    draw.text((x, y), text, font=font, fill=(*color, 255), anchor="mm")
    image.paste(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"))


def _draw_dimension_line(
    image: Image.Image,
    first: tuple[float, float],
    second: tuple[float, float],
    label: str,
    color: tuple[int, int, int],
    offset: tuple[float, float],
) -> None:
    draw = ImageDraw.Draw(image)
    first_i = _round_point(first)
    second_i = _round_point(second)
    draw.line((first_i, second_i), fill=(18, 24, 32), width=7)
    draw.line((first_i, second_i), fill=color, width=4)
    dx = second[0] - first[0]
    dy = second[1] - first[1]
    length = max(1.0, math.hypot(dx, dy))
    normal = (-dy / length, dx / length)
    for point in (first, second):
        a = (point[0] - normal[0] * 6, point[1] - normal[1] * 6)
        b = (point[0] + normal[0] * 6, point[1] + normal[1] * 6)
        draw.line((_round_point(a), _round_point(b)), fill=color, width=3)
    midpoint = (
        (first[0] + second[0]) / 2.0 + offset[0],
        (first[1] + second[1]) / 2.0 + offset[1],
    )
    _draw_label(image, midpoint, label, color)


def _draw_measurement_overlay(image: Image.Image, scene: Scene, frame_index: int) -> None:
    corners = scene.product_corners(frame_index)
    projected = _project(scene, corners)
    screen = [(item[0], item[1]) for item in projected]
    draw = ImageDraw.Draw(image)
    for first, second in BOX_EDGES:
        draw.line(
            (_round_point(screen[first]), _round_point(screen[second])),
            fill=(14, 34, 29),
            width=7,
        )
        draw.line(
            (_round_point(screen[first]), _round_point(screen[second])),
            fill=(62, 245, 170),
            width=3,
        )
    _draw_dimension_line(
        image,
        screen[0],
        screen[1],
        f"W {scene.product.width_cm:.1f} cm",
        (77, 227, 255),
        (0.0, -20.0),
    )
    _draw_dimension_line(
        image,
        screen[1],
        screen[2],
        f"D {scene.product.depth_cm:.1f} cm",
        (255, 198, 78),
        (18.0, 5.0),
    )
    _draw_dimension_line(
        image,
        screen[1],
        screen[5],
        f"H {scene.product.height_cm:.1f} cm",
        (255, 103, 171),
        (28.0, 0.0),
    )


def _draw_unmeasurable(image: Image.Image, reason: str) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.rounded_rectangle((42, 24, config.WIDTH - 42, 92), radius=10, fill=(71, 16, 23, 226), outline=(255, 108, 112, 255), width=3)
    font_large = ImageFont.load_default(size=24)
    font_small = ImageFont.load_default(size=15)
    draw.text((config.WIDTH / 2, 45), "UNMEASURABLE", font=font_large, fill=(255, 235, 235, 255), anchor="mm")
    draw.text((config.WIDTH / 2, 75), reason, font=font_small, fill=(255, 201, 201, 255), anchor="mm")
    image.paste(Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB"))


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
    states: list[str] = []
    marker_areas: list[float] = []
    occlusion_ratios: list[float] = []
    changed: list[int] = []
    for frame_index in range(config.NUM_FRAMES):
        base = Image.new("RGB", (config.WIDTH, config.HEIGHT), (0, 0, 0))
        _draw_background(base)
        _draw_ground_grid(base, scene)
        _draw_turntable(base, scene)
        marker_area = _draw_marker(base, scene, frame_index)
        product_box = _draw_product(base, scene, frame_index)
        occluder = _occluder_box(scene, frame_index, product_box)
        occlusion_ratio = 0.0
        if occluder is not None:
            occlusion_ratio = intersection_ratio(product_box, occluder)
            _draw_occluder(base, occluder)

        marker_in_frame = marker_area >= config.MIN_VALID_MARKER_AREA_PX
        if marker_in_frame:
            marker_points = _project(scene, scene.marker_corners(frame_index))
            marker_in_frame = all(
                2.0 <= point[0] < config.WIDTH - 2.0
                and 2.0 <= point[1] < config.HEIGHT - 2.0
                for point in marker_points
            )
        if occlusion_ratio >= config.SEVERE_OCCLUSION_RATIO:
            state = "product-severely-occluded"
        elif not marker_in_frame:
            state = "marker-invalid"
        else:
            state = "measured"

        target = base.copy()
        if state == "measured":
            _draw_measurement_overlay(target, scene, frame_index)
        elif state == "marker-invalid":
            _draw_unmeasurable(target, "CALIBRATION MARKER INVALID")
        else:
            _draw_unmeasurable(target, "PRODUCT SEVERELY OCCLUDED")

        inputs.append(base)
        targets.append(target)
        states.append(state)
        marker_areas.append(round(marker_area, 6))
        occlusion_ratios.append(round(occlusion_ratio, 6))
        changed.append(_changed_pixel_count(base, target))

    if not all(value > 0 for value in changed):
        raise ValueError("every Target frame must contain a measurement or abstention overlay")
    if scene.scenario == "measurable_clear" and set(states) != {"measured"}:
        raise ValueError("clear scenario must remain measurable on every frame")
    if scene.scenario == "marker_dropout" and "marker-invalid" not in states:
        raise ValueError("marker-dropout scenario never triggered abstention")
    if scene.scenario == "product_severe_occlusion" and "product-severely-occluded" not in states:
        raise ValueError("severe-occlusion scenario never triggered abstention")
    if scene.scenario == "measurable_boundary" and set(states) != {"measured"}:
        raise ValueError("boundary-valid scenario crossed the frozen calibration threshold")
    return RenderBundle(
        input_frames=tuple(inputs),
        target_frames=tuple(targets),
        input_frame_sha256=_frames_sha256(inputs),
        target_frame_sha256=_frames_sha256(targets),
        measurement_states=tuple(states),
        marker_area_px=tuple(marker_areas),
        product_occlusion_ratio=tuple(occlusion_ratios),
        changed_pixel_counts=tuple(changed),
    )


def ffmpeg_executable() -> str:
    explicit = os.environ.get("TASK618_FFMPEG_BIN")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise RuntimeError("TASK618_FFMPEG_BIN does not name a file")
        return str(path)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        system = shutil.which("ffmpeg")
        if system:
            return system
    raise RuntimeError("pinned imageio-ffmpeg or TASK618_FFMPEG_BIN is required")


def verify_locked_runtime() -> dict[str, str]:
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
        raise RuntimeError(f"formal runtime lock mismatch: expected {expected}, observed {observed}")
    binary = Path(ffmpeg_executable())
    binary_sha256 = hashlib.sha256(binary.read_bytes()).hexdigest()
    if binary_sha256 != config.FFMPEG_LINUX_AMD64_SHA256:
        raise RuntimeError("formal imageio-ffmpeg binary hash drift")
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
        raise ValueError(f"{path}: decoded {len(result.stdout)} bytes, expected {expected}")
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
    return sum((index % 256) * count for index, count in enumerate(histogram)) / (selected_pixels * 3.0)


def verify_decoded_media(sample_root: Path, rendered: RenderBundle) -> dict[str, object]:
    decoded_input = decode_frames(sample_root / "input_video.mp4")
    decoded_target = decode_frames(sample_root / "target_video.mp4")
    input_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(rendered.input_frames, decoded_input, strict=True)
    ]
    target_psnr = [
        _psnr(expected, observed)
        for expected, observed in zip(rendered.target_frames, decoded_target, strict=True)
    ]
    outside = [
        _outside_mean_abs(expected_input, expected_target, observed_input, observed_target)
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
        raise ValueError(f"decoded PSNR {minimum_psnr:.3f} is below {config.MIN_DECODED_PSNR_DB}")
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
