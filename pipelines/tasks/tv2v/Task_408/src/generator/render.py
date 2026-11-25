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

from PIL import Image, ImageChops, ImageDraw, ImageFont

from . import config
from .models import ObjectState, Scene, number
from .physics import (
    critical_position,
    monotonic_critical_position,
    shape_bounds,
    solve_surface_y,
)


@dataclass(frozen=True)
class RenderBundle:
    input_frames: tuple[Image.Image, ...]
    target_frames: tuple[Image.Image, ...]
    input_frame_sha256: str
    target_frame_sha256: str
    analytic_final_frame_sha256: str
    target_surface_y: tuple[float, ...]
    target_centers_y: tuple[tuple[float, ...], ...]
    target_volume_residual_px2: tuple[float, ...]
    ripple_amplitude_px: tuple[float, ...]
    maximum_volume_residual_px2: float
    final_state_pixel_exact: bool
    final_static_frames_identical: bool


def _round_pixel(value: float) -> int:
    return math.floor(value + 0.5)


def _frames_sha256(frames: Iterable[Image.Image]) -> str:
    digest = hashlib.sha256()
    for frame in frames:
        digest.update(frame.tobytes())
    return digest.hexdigest()


def _frame_sha256(frame: Image.Image) -> str:
    return hashlib.sha256(frame.tobytes()).hexdigest()


def _font(size: int) -> ImageFont.ImageFont:
    return ImageFont.load_default(size=size)


def _draw_checked_text(
    draw: ImageDraw.ImageDraw,
    position: tuple[int, int],
    value: str,
    *,
    size: int,
    fill: tuple[int, int, int],
    anchor: str | None = None,
    bounds: tuple[int, int, int, int] | None = None,
) -> None:
    """Draw model-visible text only when its complete glyph box is in bounds."""

    if size < config.MIN_VISIBLE_FONT_SIZE:
        raise ValueError(
            f"text {value!r} uses size {size}, below "
            f"minimum {config.MIN_VISIBLE_FONT_SIZE}"
        )
    font = _font(size)
    text_bounds = draw.textbbox(position, value, font=font, anchor=anchor)
    allowed = bounds or (0, 0, config.WIDTH - 1, config.HEIGHT - 1)
    if (
        text_bounds[0] < allowed[0]
        or text_bounds[1] < allowed[1]
        or text_bounds[2] > allowed[2]
        or text_bounds[3] > allowed[3]
    ):
        raise ValueError(
            f"text {value!r} at size {size} exceeds bounds: "
            f"observed={text_bounds}, allowed={allowed}"
        )
    draw.text(position, value, font=font, fill=fill, anchor=anchor)


def _shape_mask(
    item: ObjectState, center_y: float
) -> tuple[Image.Image, tuple[int, int, int, int], list[tuple[int, int]] | None]:
    center_x = item.center_x
    half_width = item.shape.width / 2.0
    half_height = item.shape.height / 2.0
    box = (
        _round_pixel(center_x - half_width),
        _round_pixel(center_y - half_height),
        _round_pixel(center_x + half_width),
        _round_pixel(center_y + half_height),
    )
    mask = Image.new("L", (config.WIDTH, config.HEIGHT), 0)
    draw = ImageDraw.Draw(mask)
    polygon: list[tuple[int, int]] | None = None
    if item.shape.kind == "rectangle":
        draw.rectangle(box, fill=255)
    elif item.shape.kind == "circle":
        draw.ellipse(box, fill=255)
    elif item.shape.kind == "triangle":
        polygon = [
            (_round_pixel(center_x), box[1]),
            (box[0], box[3]),
            (box[2], box[3]),
        ]
        draw.polygon(polygon, fill=255)
    else:
        raise ValueError(f"unsupported shape: {item.shape.kind}")
    return mask, box, polygon


def _draw_texture_pattern(
    layer: Image.Image, item: ObjectState, box: tuple[int, int, int, int]
) -> None:
    draw = ImageDraw.Draw(layer)
    line = item.material.line_color
    phase = item.texture_phase
    left, top, right, bottom = box
    texture = item.material.texture
    if texture == "bubbles":
        for y in range(top - 8 + phase % 5, bottom + 8, 8):
            for x in range(left - 8 + (phase + y) % 7, right + 8, 9):
                radius = 1 + ((x + y + phase) % 2)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius),
                    outline=line,
                    width=1,
                )
    elif texture == "grain":
        for offset in range(-12, 16, 6):
            points = []
            for x in range(left - 4, right + 5, 3):
                y = (
                    (top + bottom) // 2
                    + offset
                    + _round_pixel(1.8 * math.sin((x + phase) * 0.22))
                )
                points.append((x, y))
            draw.line(points, fill=line, width=1)
    elif texture == "droplets":
        for y in range(top - 5 + phase % 7, bottom + 7, 9):
            for x in range(left - 5 + (phase + y) % 8, right + 7, 10):
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=line, width=1)
                draw.line((x, y - 4, x, y - 2), fill=line, width=1)
    elif texture == "facets":
        for x in range(left - 30 + phase % 7, right + 30, 8):
            draw.line((x, bottom + 4, x + 26, top - 4), fill=line, width=1)
            draw.line((x, top - 4, x + 18, bottom + 4), fill=line, width=1)
    elif texture == "waves":
        for y in range(top + 4 + phase % 4, bottom, 7):
            points = [
                (x, y + _round_pixel(1.5 * math.sin((x + phase) * 0.32)))
                for x in range(left - 2, right + 3, 2)
            ]
            draw.line(points, fill=line, width=1)
    elif texture == "crosshatch":
        for x in range(left - 30 + phase % 6, right + 30, 7):
            draw.line((x, bottom + 5, x + 30, top - 5), fill=line, width=1)
            draw.line((x, top - 5, x + 30, bottom + 5), fill=line, width=1)
    elif texture == "checker":
        cell = 6
        for y in range(top - cell, bottom + cell, cell):
            for x in range(left - cell, right + cell, cell):
                if ((x // cell) + (y // cell) + phase) % 2 == 0:
                    draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=line)
    elif texture in {"dots", "speckles"}:
        step = 6 if texture == "dots" else 5
        for y in range(top - step + phase % step, bottom + step, step):
            for x in range(left - step + (phase * 3 + y) % step, right + step, step):
                radius = 1 if texture == "dots" else ((x + 2 * y + phase) % 2)
                draw.ellipse(
                    (x - radius, y - radius, x + radius, y + radius), fill=line
                )
    elif texture == "bands":
        for y in range(top - 3 + phase % 5, bottom + 4, 5):
            draw.line(
                (left - 3, y, right + 3, y),
                fill=line,
                width=2 if (y + phase) % 10 == 0 else 1,
            )
    else:
        raise ValueError(f"unsupported texture: {texture}")


def _draw_object(image: Image.Image, item: ObjectState, center_y: float) -> None:
    mask, box, polygon = _shape_mask(item, center_y)
    texture = Image.new("RGB", image.size, item.material.color)
    _draw_texture_pattern(texture, item, box)
    image.paste(texture, (0, 0), mask)
    draw = ImageDraw.Draw(image)
    outline = item.material.line_color
    if item.shape.kind == "rectangle":
        draw.rectangle(box, outline=outline, width=2)
    elif item.shape.kind == "circle":
        draw.ellipse(box, outline=outline, width=2)
    else:
        assert polygon is not None
        draw.line(polygon + [polygon[0]], fill=outline, width=2, joint="curve")
    badge_center = (_round_pixel(item.center_x), _round_pixel(center_y))
    badge_radius = config.BADGE_RADIUS
    draw.ellipse(
        (
            badge_center[0] - badge_radius,
            badge_center[1] - badge_radius,
            badge_center[0] + badge_radius,
            badge_center[1] + badge_radius,
        ),
        fill=(248, 249, 251),
        outline=outline,
        width=1,
    )
    _draw_checked_text(
        draw,
        (badge_center[0], badge_center[1]),
        item.object_id,
        size=config.BADGE_FONT_SIZE,
        fill=config.COLORS["text"],
        anchor="mm",
        bounds=(
            badge_center[0] - badge_radius,
            badge_center[1] - badge_radius,
            badge_center[0] + badge_radius,
            badge_center[1] + badge_radius,
        ),
    )


def _wave_points(
    scene: Scene, mean_y: float, amplitude: float
) -> list[tuple[int, int]]:
    points: list[tuple[int, int]] = []
    for x in range(
        _round_pixel(config.TANK_INNER_LEFT), _round_pixel(config.TANK_INNER_RIGHT) + 1
    ):
        local = x - config.TANK_INNER_LEFT
        displacement = amplitude * (
            0.68 * math.sin(scene.ripple_frequency * local + scene.ripple_phase)
            + 0.32
            * math.sin(
                scene.ripple_frequency * 1.73 * local - scene.ripple_phase * 0.61 + 0.8
            )
        )
        points.append((x, _round_pixel(mean_y + displacement)))
    return points


def _water_polygon(points: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    return [
        *points,
        (points[-1][0], _round_pixel(config.TANK_BOTTOM)),
        (points[0][0], _round_pixel(config.TANK_BOTTOM)),
    ]


def _draw_tank_background(
    image: Image.Image, scene: Scene, surface_y: float, ripple_amplitude: float
) -> list[tuple[int, int]]:
    draw = ImageDraw.Draw(image)
    draw.rectangle(
        (
            config.TANK_OUTER_LEFT,
            _round_pixel(config.TANK_TOP),
            config.TANK_OUTER_RIGHT,
            _round_pixel(config.TANK_BOTTOM + 4.0),
        ),
        fill=config.COLORS["tank_glass"],
    )
    wave = _wave_points(scene, surface_y, ripple_amplitude)
    liquid_back = tuple(
        _round_pixel(0.68 * channel + 0.32 * 255) for channel in scene.liquid.color
    )
    draw.polygon(_water_polygon(wave), fill=liquid_back)
    return wave


def _draw_water_front(
    image: Image.Image, scene: Scene, wave: Sequence[tuple[int, int]]
) -> None:
    overlay = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.polygon(_water_polygon(wave), fill=(*scene.liquid.color, 55))
    image.alpha_composite(overlay)


def _draw_tank_edges(image: Image.Image, wave: Sequence[tuple[int, int]]) -> None:
    draw = ImageDraw.Draw(image)
    left = config.TANK_OUTER_LEFT
    right = config.TANK_OUTER_RIGHT
    top = _round_pixel(config.TANK_TOP)
    bottom = _round_pixel(config.TANK_BOTTOM + 4.0)
    draw.line(
        (left, top, left, bottom, right, bottom, right, top),
        fill=config.COLORS["tank_edge"],
        width=5,
        joint="curve",
    )
    draw.line(
        (left + 4, top + 1, left + 4, bottom - 5),
        fill=config.COLORS["tank_highlight"],
        width=2,
    )
    draw.line(wave, fill=config.COLORS["surface"], width=2)
    draw.line(wave, fill=config.COLORS["tank_edge"], width=1)


def _draw_clamp(image: Image.Image, item: ObjectState, openness: float) -> None:
    draw = ImageDraw.Draw(image)
    _min_x, min_y, _max_x, _max_y = shape_bounds(item.shape)
    anchor_x = _round_pixel(item.center_x)
    clamp_y = _round_pixel(item.held_center_y + min_y - 5.0)
    draw.line(
        (anchor_x - 19, 18, anchor_x + 19, 18), fill=config.COLORS["rail"], width=4
    )
    draw.line(
        (anchor_x, 18, anchor_x, clamp_y - 3), fill=config.COLORS["clamp_dark"], width=2
    )
    spread = _round_pixel(4.0 + openness * 15.0)
    drop = _round_pixel(7.0 - openness * 3.0)
    draw.line(
        (anchor_x - 2, clamp_y, anchor_x - spread, clamp_y + drop),
        fill=config.COLORS["clamp"],
        width=4,
    )
    draw.line(
        (anchor_x + 2, clamp_y, anchor_x + spread, clamp_y + drop),
        fill=config.COLORS["clamp"],
        width=4,
    )
    draw.ellipse(
        (anchor_x - 4, clamp_y - 4, anchor_x + 4, clamp_y + 4),
        fill=config.COLORS["clamp_dark"],
    )


def _draw_material_swatch(image: Image.Image, item: ObjectState, top: int) -> None:
    left = config.LEGEND_LEFT + 7
    temporary = ObjectState(
        object_id=item.object_id,
        material=item.material,
        outcome=item.outcome,
        density_ratio=item.density_ratio,
        shape=type(item.shape)("rectangle", 18.0, 14.0),
        center_x=float(left + 9),
        held_center_y=float(top + 7),
        contact_center_y=float(top + 7),
        final_center_y=float(top + 7),
        total_area=252.0,
        final_submerged_area=0.0,
        final_submerged_fraction=0.0,
        displaced_area=0.0,
        final_waterline_cut_local=None,
        motion_omega=0.0,
        entry_velocity=0.0,
        texture_phase=item.texture_phase,
    )
    _draw_object(image, temporary, float(top + 7))


def _draw_legend(image: Image.Image, scene: Scene) -> None:
    draw = ImageDraw.Draw(image)
    left = config.LEGEND_LEFT
    right = config.WIDTH - 4
    draw.rounded_rectangle(
        (left, config.LEGEND_TOP, right, config.HEIGHT - 8),
        radius=6,
        fill=config.COLORS["panel"],
        outline=config.COLORS["panel_border"],
        width=1,
    )
    panel_bounds = (left + 1, config.LEGEND_TOP + 1, right - 1, config.HEIGHT - 9)
    _draw_checked_text(
        draw,
        (left + 7, 12),
        "BUOYANCY LAB",
        size=config.TITLE_FONT_SIZE,
        fill=config.COLORS["muted_text"],
        bounds=panel_bounds,
    )
    _draw_checked_text(
        draw,
        (left + 7, 28),
        "DENSITY kg/m3",
        size=config.LEGEND_HEADER_FONT_SIZE,
        fill=config.COLORS["text"],
        bounds=panel_bounds,
    )
    draw.line((left + 6, 47, right - 6, 47), fill=(190, 196, 205), width=1)
    draw.rectangle(
        (left + 7, 54, left + 27, 71),
        fill=scene.liquid.color,
        outline=config.COLORS["tank_edge"],
        width=1,
    )
    _draw_checked_text(
        draw,
        (left + 32, 52),
        f"LIQ {scene.liquid.label}",
        size=config.LEGEND_LABEL_FONT_SIZE,
        fill=config.COLORS["text"],
        bounds=panel_bounds,
    )
    _draw_checked_text(
        draw,
        (left + 32, 65),
        str(scene.liquid.density),
        size=config.LEGEND_VALUE_FONT_SIZE,
        fill=config.COLORS["text"],
        bounds=panel_bounds,
    )
    draw.line((left + 6, 83, right - 6, 83), fill=(210, 214, 221), width=1)
    for index, item in enumerate(scene.objects):
        top = 90 + index * 55
        _draw_material_swatch(image, item, top)
        _draw_checked_text(
            draw,
            (left + 30, top - 2),
            item.material.label,
            size=config.LEGEND_LABEL_FONT_SIZE,
            fill=config.COLORS["text"],
            bounds=panel_bounds,
        )
        _draw_checked_text(
            draw,
            (left + 30, top + 12),
            str(item.material.density),
            size=config.LEGEND_VALUE_FONT_SIZE,
            fill=config.COLORS["text"],
            bounds=panel_bounds,
        )
        _draw_checked_text(
            draw,
            (left + 7, top + 28),
            item.material.texture.upper(),
            size=config.LEGEND_TEXTURE_FONT_SIZE,
            fill=config.COLORS["muted_text"],
            bounds=panel_bounds,
        )
        draw.line(
            (left + 6, top + 45, right - 6, top + 45), fill=(222, 225, 231), width=1
        )
    _draw_checked_text(
        draw,
        (left + 7, 198),
        "READ VALUES",
        size=config.LEGEND_HINT_FONT_SIZE,
        fill=config.COLORS["muted_text"],
        bounds=panel_bounds,
    )
    _draw_checked_text(
        draw,
        (left + 7, 214),
        "COMPARE",
        size=config.LEGEND_HINT_FONT_SIZE,
        fill=config.COLORS["muted_text"],
        bounds=panel_bounds,
    )
    _draw_checked_text(
        draw,
        (left + 7, 229),
        "DENSITY",
        size=config.LEGEND_HINT_FONT_SIZE,
        fill=config.COLORS["muted_text"],
        bounds=panel_bounds,
    )


def _render_state(
    scene: Scene,
    centers_y: Sequence[float],
    surface_y: float,
    ripple_amplitude: float,
    *,
    clamp_openness: float,
) -> Image.Image:
    image = Image.new(
        "RGBA", (config.WIDTH, config.HEIGHT), (*config.COLORS["background"], 255)
    )
    wave = _draw_tank_background(image, scene, surface_y, ripple_amplitude)
    for item in scene.objects:
        _draw_clamp(image, item, clamp_openness)
    for item, center_y in zip(scene.objects, centers_y, strict=True):
        _draw_object(image, item, center_y)
    _draw_water_front(image, scene, wave)
    _draw_tank_edges(image, wave)
    _draw_legend(image, scene)
    return image.convert("RGB")


def _input_center(item: ObjectState, frame_index: int) -> float:
    if frame_index <= config.RELEASE_FRAME:
        return item.held_center_y
    denominator = config.INPUT_NUM_FRAMES - 1 - config.RELEASE_FRAME
    progress = (frame_index - config.RELEASE_FRAME) / denominator
    destination = item.contact_center_y - config.PRECONTACT_GAP_PX
    return item.held_center_y + (destination - item.held_center_y) * progress * progress


def _clamp_openness(frame_index: int) -> float:
    if frame_index <= config.CLAMP_OPEN_START_FRAME:
        return 0.0
    if frame_index >= config.RELEASE_FRAME:
        return 1.0
    return (frame_index - config.CLAMP_OPEN_START_FRAME) / (
        config.RELEASE_FRAME - config.CLAMP_OPEN_START_FRAME
    )


def _target_center(item: ObjectState, frame_index: int) -> float:
    if frame_index >= config.DYNAMIC_TARGET_FRAMES:
        return item.final_center_y
    time_seconds = frame_index / config.FPS
    if item.outcome == "float":
        return critical_position(
            initial=item.contact_center_y,
            equilibrium=item.final_center_y,
            time_seconds=time_seconds,
            omega=item.motion_omega,
            initial_velocity=item.entry_velocity,
        )
    return monotonic_critical_position(
        initial=item.contact_center_y,
        equilibrium=item.final_center_y,
        time_seconds=time_seconds,
        omega=item.motion_omega,
    )


def _ripple_amplitude(frame_index: int) -> float:
    if frame_index <= 0 or frame_index >= config.DYNAMIC_TARGET_FRAMES - 1:
        return 0.0
    time_seconds = frame_index / config.FPS
    progress = frame_index / (config.DYNAMIC_TARGET_FRAMES - 1)
    return (
        7.0
        * (1.0 - math.exp(-5.2 * time_seconds))
        * math.exp(-0.82 * time_seconds)
        * (1.0 - progress) ** 1.35
    )


def render_analytic_final(scene: Scene) -> Image.Image:
    return _render_state(
        scene,
        [item.final_center_y for item in scene.objects],
        scene.final_surface_y,
        0.0,
        clamp_openness=1.0,
    )


def render_frames(scene: Scene) -> RenderBundle:
    inputs: list[Image.Image] = []
    for frame_index in range(config.INPUT_NUM_FRAMES):
        centers = [_input_center(item, frame_index) for item in scene.objects]
        inputs.append(
            _render_state(
                scene,
                centers,
                scene.initial_surface_y,
                0.0,
                clamp_openness=_clamp_openness(frame_index),
            )
        )
    for item, center_y in zip(
        scene.objects,
        [_input_center(item, config.INPUT_NUM_FRAMES - 1) for item in scene.objects],
        strict=True,
    ):
        bottom = center_y + shape_bounds(item.shape)[3]
        if abs(scene.initial_surface_y - bottom - config.PRECONTACT_GAP_PX) > 1e-9:
            raise ValueError("Input does not end at the frozen pre-contact gap")

    targets: list[Image.Image] = []
    surfaces: list[float] = []
    centers_trace: list[tuple[float, ...]] = []
    residuals: list[float] = []
    amplitudes: list[float] = []
    for frame_index in range(config.TARGET_NUM_FRAMES):
        centers = tuple(_target_center(item, frame_index) for item in scene.objects)
        if frame_index >= config.DYNAMIC_TARGET_FRAMES:
            surface = scene.final_surface_y
            residual = scene.surface_volume_residual
        else:
            surface, residual = solve_surface_y(
                scene.objects, centers, scene.initial_surface_y
            )
        amplitude = _ripple_amplitude(frame_index)
        targets.append(
            _render_state(
                scene,
                centers,
                surface,
                amplitude,
                clamp_openness=1.0,
            )
        )
        centers_trace.append(centers)
        surfaces.append(surface)
        residuals.append(residual)
        amplitudes.append(amplitude)

    analytic_final = render_analytic_final(scene)
    final_exact = targets[-1].tobytes() == analytic_final.tobytes()
    final_frames = targets[-config.FINAL_STATIC_FRAMES :]
    final_identical = all(
        frame.tobytes() == final_frames[0].tobytes() for frame in final_frames[1:]
    )
    if not final_exact or not final_identical:
        raise ValueError("final Target frames do not equal analytical static truth")
    maximum_residual = max(residuals)
    if maximum_residual > config.MAX_VOLUME_RESIDUAL_PX2:
        raise ValueError("animated volume conservation residual exceeds tolerance")
    if amplitudes[-config.FINAL_STATIC_FRAMES :] != [0.0] * config.FINAL_STATIC_FRAMES:
        raise ValueError("final static frames retain ripple amplitude")
    return RenderBundle(
        input_frames=tuple(inputs),
        target_frames=tuple(targets),
        input_frame_sha256=_frames_sha256(inputs),
        target_frame_sha256=_frames_sha256(targets),
        analytic_final_frame_sha256=_frame_sha256(analytic_final),
        target_surface_y=tuple(surfaces),
        target_centers_y=tuple(centers_trace),
        target_volume_residual_px2=tuple(residuals),
        ripple_amplitude_px=tuple(amplitudes),
        maximum_volume_residual_px2=maximum_residual,
        final_state_pixel_exact=final_exact,
        final_static_frames_identical=final_identical,
    )


def ffmpeg_executable() -> str:
    explicit = os.environ.get("TASK408_FFMPEG_BIN")
    if explicit:
        path = Path(explicit)
        if not path.is_file():
            raise RuntimeError("TASK408_FFMPEG_BIN does not name a file")
        return str(path)
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        system = shutil.which("ffmpeg")
        if system:
            return system
    raise RuntimeError("pinned imageio-ffmpeg or TASK408_FFMPEG_BIN is required")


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
        raise RuntimeError(
            f"formal runtime lock mismatch: expected {expected}, observed {observed}"
        )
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


def encoder_command(output_path: Path) -> list[str]:
    """Return the single canonical Task_408 video encoding command."""

    return [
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
        "-qp",
        str(config.ENCODER_QP),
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


def encode_frames(frames: Sequence[Image.Image], output_path: Path) -> None:
    if len(frames) not in {config.INPUT_NUM_FRAMES, config.TARGET_NUM_FRAMES}:
        raise ValueError("encoder received an unsupported frame count")
    payload = b"".join(frame.tobytes() for frame in frames)
    command = encoder_command(output_path)
    subprocess.run(command, input=payload, check=True, capture_output=True)


def decode_frames(path: Path, expected_count: int) -> tuple[Image.Image, ...]:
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
    return math.inf if mse == 0.0 else 10.0 * math.log10((255.0 * 255.0) / mse)


def verify_decoded_media(
    sample_root: Path, rendered: RenderBundle
) -> dict[str, object]:
    decoded_input = decode_frames(
        sample_root / "input_video.mp4", config.INPUT_NUM_FRAMES
    )
    decoded_target = decode_frames(
        sample_root / "target_video.mp4", config.TARGET_NUM_FRAMES
    )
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
    minimum = min(input_psnr + target_psnr)
    if minimum < config.MIN_DECODED_PSNR_DB:
        raise ValueError(
            f"decoded PSNR {minimum:.3f} is below {config.MIN_DECODED_PSNR_DB}"
        )
    decoded_final = decoded_target[-config.FINAL_STATIC_FRAMES :]
    decoded_settled_tail = decoded_final[1:]
    decoded_tail_identical = all(
        frame.tobytes() == decoded_settled_tail[0].tobytes()
        for frame in decoded_settled_tail[1:]
    )
    if not decoded_tail_identical:
        raise ValueError("decoded settled tail frames are not pixel-identical")
    transition_differences = [
        abs(first - second)
        for first, second in zip(
            decoded_final[0].tobytes(), decoded_settled_tail[0].tobytes(), strict=True
        )
    ]
    transition_maximum = max(transition_differences)
    transition_mean = sum(transition_differences) / len(transition_differences)
    if (
        transition_maximum > config.MAX_DECODED_FINAL_TRANSITION_ABS
        or transition_mean > config.MAX_DECODED_FINAL_TRANSITION_MEAN_ABS
    ):
        raise ValueError("decoded final static frames are not pixel-identical")
    return {
        "complete_decode": True,
        "input_num_frames": len(decoded_input),
        "target_num_frames": len(decoded_target),
        "minimum_input_psnr_db": round(min(input_psnr), 6),
        "minimum_target_psnr_db": round(min(target_psnr), 6),
        "decoded_settled_tail_frame_count": len(decoded_settled_tail),
        "decoded_settled_tail_frames_identical": decoded_tail_identical,
        "decoded_final_static_frames_identical": (
            decoded_tail_identical and transition_maximum == 0
        ),
        "decoded_first_static_transition_max_abs": transition_maximum,
        "decoded_first_static_transition_mean_abs": round(transition_mean, 9),
        "decoded_final_frame_sha256": hashlib.sha256(
            decoded_final[-1].tobytes()
        ).hexdigest(),
    }


def render_trace_json(rendered: RenderBundle) -> dict[str, object]:
    return {
        "input_raw_frames_sha256": rendered.input_frame_sha256,
        "target_raw_frames_sha256": rendered.target_frame_sha256,
        "analytic_final_frame_sha256": rendered.analytic_final_frame_sha256,
        "final_state_pixel_exact": rendered.final_state_pixel_exact,
        "final_static_frames_identical": rendered.final_static_frames_identical,
        "final_static_frame_count": config.FINAL_STATIC_FRAMES,
        "target_surface_y_px": [number(item) for item in rendered.target_surface_y],
        "target_object_centers_y_px": [
            [number(value) for value in row] for row in rendered.target_centers_y
        ],
        "target_volume_residual_px2": [
            number(item) for item in rendered.target_volume_residual_px2
        ],
        "maximum_volume_residual_px2": number(rendered.maximum_volume_residual_px2),
        "ripple_amplitude_px": [number(item) for item in rendered.ripple_amplitude_px],
    }
