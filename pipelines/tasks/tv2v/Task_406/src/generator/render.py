"""Deterministic top-down 2D fold, punch, and unfold renderer."""

from __future__ import annotations

import hashlib
import json
import math
import platform
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw
from PIL import __version__ as pillow_version

from . import config
from .geometry import apply_transform
from .models import FlatHole, FoldRecord, Fragment, Scene


@dataclass(frozen=True)
class RenderBundle:
    input_frames: np.ndarray
    target_frames: np.ndarray
    input_timeline: tuple[dict[str, object], ...]
    target_timeline: tuple[dict[str, object], ...]
    input_raw_frames_sha256: str
    target_raw_frames_sha256: str
    boundary_raw_frame_sha256: str


def encoder_identity(*, require_canonical: bool = False) -> dict[str, object]:
    versions = {
        "numpy": np.__version__,
        "pillow": pillow_version,
        "imageio_ffmpeg": getattr(imageio_ffmpeg, "__version__", "unknown"),
    }
    expected = {"numpy": "2.2.6", "pillow": "12.0.0", "imageio_ffmpeg": "0.6.0"}
    if versions != expected:
        raise RuntimeError(f"dependency version drift: expected {expected}, observed {versions}")
    executable = Path(imageio_ffmpeg.get_ffmpeg_exe())
    result = subprocess.run(
        [str(executable), "-version"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    machine = platform.machine().lower()
    if machine in {"amd64", "x86_64"}:
        machine = "x86_64"
    observed_platform = f"{platform.system().lower()}-{machine}"
    executable_digest = hashlib.sha256(executable.read_bytes()).hexdigest()
    canonical_match = (
        observed_platform == config.CANONICAL_ENCODER_PLATFORM
        and executable_digest == config.CANONICAL_FFMPEG_SHA256
    )
    if require_canonical and not canonical_match:
        raise RuntimeError(
            "formal Task_406 generation requires canonical FFmpeg "
            f"{config.CANONICAL_FFMPEG_SHA256} on {config.CANONICAL_ENCODER_PLATFORM}; "
            f"observed {executable_digest} on {observed_platform}"
        )
    return {
        **versions,
        "platform": observed_platform,
        "ffmpeg_first_line": result.stdout.splitlines()[0].strip(),
        "ffmpeg_binary_sha256": executable_digest,
        "canonical_platform": config.CANONICAL_ENCODER_PLATFORM,
        "canonical_ffmpeg_sha256": config.CANONICAL_FFMPEG_SHA256,
        "canonical_binary_match": canonical_match,
        "canonical_encoder_spec": config.ENCODER_SPEC,
    }


def _smoothstep(value: float) -> float:
    bounded = min(1.0, max(0.0, float(value)))
    return bounded * bounded * (3.0 - 2.0 * bounded)


def _mix_color(
    left: tuple[int, int, int],
    right: tuple[int, int, int],
    alpha: float,
) -> tuple[int, int, int]:
    return tuple(
        int(round(a * (1.0 - alpha) + b * alpha)) for a, b in zip(left, right, strict=True)
    )


def _world_to_pixel(points: np.ndarray) -> list[tuple[int, int]]:
    result = []
    for x, y in np.asarray(points, dtype=np.float64):
        result.append(
            (
                int(round(config.PAPER_MARGIN_PX + x * config.PAPER_SIDE_PX)),
                int(round(config.PAPER_MARGIN_PX + y * config.PAPER_SIDE_PX)),
            )
        )
    return result


def _interpolated_transform(
    fragment: Fragment,
    from_stage: int,
    to_stage: int,
    progress: float,
) -> np.ndarray:
    left = fragment.transforms[from_stage]
    right = fragment.transforms[to_stage]
    return left * (1.0 - progress) + right * progress


def _circle_polygon(center: np.ndarray, radius: float, vertices: int = 28) -> np.ndarray:
    angles = np.linspace(0.0, math.tau, vertices, endpoint=False, dtype=np.float64)
    return center[None, :] + radius * np.column_stack((np.cos(angles), np.sin(angles)))


def _draw_original_pattern(
    draw: ImageDraw.ImageDraw,
    fragment: Fragment,
    matrix: np.ndarray,
    *,
    orientation_alpha: float,
    scene: Scene,
) -> None:
    palette = scene.plan.palette
    front_pattern = palette.front_pattern_rgb
    back_pattern = palette.back_pattern_rgb
    color = _mix_color(front_pattern, back_pattern, orientation_alpha)
    for value in (0.25, 0.5, 0.75):
        vertical = apply_transform(matrix, np.asarray(((value, 0.0), (value, 1.0))))
        horizontal = apply_transform(matrix, np.asarray(((0.0, value), (1.0, value))))
        draw.line(_world_to_pixel(vertical), fill=color, width=1)
        draw.line(_world_to_pixel(horizontal), fill=color, width=1)
    if orientation_alpha >= 0.25:
        for start in np.linspace(-0.75, 0.75, 7):
            diagonal = apply_transform(
                matrix,
                np.asarray(((start, 0.0), (start + 1.0, 1.0)), dtype=np.float64),
            )
            draw.line(_world_to_pixel(diagonal), fill=color, width=1)


def _hole_progress_for(hole: FlatHole, progress_by_punch: tuple[float, ...]) -> float:
    if hole.punch_index >= len(progress_by_punch):
        return 0.0
    return min(1.0, max(0.0, float(progress_by_punch[hole.punch_index])))


def _draw_fragment(
    canvas: Image.Image,
    fragment: Fragment,
    scene: Scene,
    *,
    matrix: np.ndarray,
    from_stage: int,
    to_stage: int,
    progress: float,
    progress_by_punch: tuple[float, ...],
) -> None:
    polygon = apply_transform(matrix, fragment.original_polygon)
    pixel_polygon = _world_to_pixel(polygon)
    if len(set(pixel_polygon)) < 3:
        return

    palette = scene.plan.palette
    from_orientation = fragment.orientations[from_stage]
    to_orientation = fragment.orientations[to_stage]
    if from_orientation == to_orientation:
        orientation_alpha = float(from_orientation)
    else:
        orientation_alpha = progress if from_orientation == 0 else 1.0 - progress
    fill = _mix_color(palette.front_rgb, palette.back_rgb, orientation_alpha)

    mask = Image.new("L", (config.WIDTH, config.HEIGHT), 0)
    mask_draw = ImageDraw.Draw(mask)
    mask_draw.polygon(pixel_polygon, fill=255)

    paper = Image.new("RGBA", (config.WIDTH, config.HEIGHT), fill + (255,))
    paper_draw = ImageDraw.Draw(paper)
    _draw_original_pattern(
        paper_draw,
        fragment,
        matrix,
        orientation_alpha=orientation_alpha,
        scene=scene,
    )

    holes = [hole for hole in scene.flat_holes if hole.layer_path == fragment.path]
    for hole in holes:
        hole_progress = _smoothstep(_hole_progress_for(hole, progress_by_punch))
        if hole_progress <= 0.0:
            continue
        hole_polygon = apply_transform(
            matrix,
            _circle_polygon(hole.original_xy, config.HOLE_RADIUS * hole_progress),
        )
        pixel_hole = _world_to_pixel(hole_polygon)
        paper_draw.line(pixel_hole + [pixel_hole[0]], fill=(38, 40, 42, 255), width=2)
        mask_draw.polygon(pixel_hole, fill=0)

    paper.putalpha(mask)
    canvas.alpha_composite(paper)
    outline = ImageDraw.Draw(canvas)
    outline.line(pixel_polygon + [pixel_polygon[0]], fill=palette.edge_rgb + (185,), width=1)


def _draw_background(scene: Scene) -> Image.Image:
    palette = scene.plan.palette
    canvas = Image.new("RGBA", (config.WIDTH, config.HEIGHT), palette.desk_rgb + (255,))
    draw = ImageDraw.Draw(canvas)
    spacing = 24
    for coordinate in range(0, config.WIDTH, spacing):
        draw.line(
            ((coordinate, 0), (coordinate, config.HEIGHT - 1)),
            fill=palette.desk_grid_rgb + (100,),
            width=1,
        )
        draw.line(
            ((0, coordinate), (config.WIDTH - 1, coordinate)),
            fill=palette.desk_grid_rgb + (100,),
            width=1,
        )
    draw.rectangle(
        (
            config.PAPER_MARGIN_PX - 4,
            config.PAPER_MARGIN_PX - 4,
            config.PAPER_MARGIN_PX + config.PAPER_SIDE_PX + 4,
            config.PAPER_MARGIN_PX + config.PAPER_SIDE_PX + 4,
        ),
        outline=palette.desk_grid_rgb + (155,),
        width=1,
    )
    return canvas


def _draw_dashed_crease(canvas: Image.Image, fold: FoldRecord) -> None:
    start, end = np.asarray(_world_to_pixel(fold.crease_segment), dtype=np.float64)
    delta = end - start
    length = float(np.linalg.norm(delta))
    if length <= 0.0:
        return
    direction = delta / length
    draw = ImageDraw.Draw(canvas)
    dash = 8.0
    gap = 5.0
    position = 0.0
    color = canvas.getpixel((0, 0))
    crease_rgb = (230, 72, 72, 220) if sum(color[:3]) < 360 else (125, 35, 35, 220)
    while position < length:
        finish = min(length, position + dash)
        point_a = start + direction * position
        point_b = start + direction * finish
        draw.line((tuple(point_a), tuple(point_b)), fill=crease_rgb, width=2)
        position += dash + gap


def _draw_punch_tool(canvas: Image.Image, point: np.ndarray, phase: float) -> None:
    x, y = _world_to_pixel(point[None, :])[0]
    bounded = min(1.0, max(0.0, phase))
    radius = int(round(13.0 - 4.0 * bounded))
    opacity = int(round(220.0 * (1.0 - 0.65 * bounded)))
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=(192, 199, 204, opacity),
        outline=(245, 247, 248, min(255, opacity + 25)),
        width=2,
    )
    inner = max(2, radius // 3)
    draw.ellipse(
        (x - inner, y - inner, x + inner, y + inner),
        fill=(48, 52, 55, opacity),
    )
    canvas.alpha_composite(overlay)


def render_state(
    scene: Scene,
    *,
    from_stage: int,
    to_stage: int | None = None,
    progress: float = 0.0,
    punch_progress: tuple[float, ...] = (),
    active_fold: FoldRecord | None = None,
    punch_tool: tuple[np.ndarray, float] | None = None,
) -> np.ndarray:
    if to_stage is None:
        to_stage = from_stage
        progress = 0.0
    if not 0 <= from_stage <= scene.final_stage or not 0 <= to_stage <= scene.final_stage:
        raise ValueError("render stage lies outside fragment history")
    progress = min(1.0, max(0.0, float(progress)))
    canvas = _draw_background(scene)

    order_stage = from_stage if progress < 0.5 else to_stage
    fragments = sorted(
        scene.fragments,
        key=lambda item: (item.orders[order_stage], item.path),
    )
    for fragment in fragments:
        matrix = _interpolated_transform(fragment, from_stage, to_stage, progress)
        _draw_fragment(
            canvas,
            fragment,
            scene,
            matrix=matrix,
            from_stage=from_stage,
            to_stage=to_stage,
            progress=progress,
            progress_by_punch=punch_progress,
        )
    if active_fold is not None:
        _draw_dashed_crease(canvas, active_fold)
    if punch_tool is not None:
        _draw_punch_tool(canvas, punch_tool[0], punch_tool[1])
    return np.asarray(canvas.convert("RGB"), dtype=np.uint8)


def _append_event(
    frames: list[np.ndarray],
    timeline: list[dict[str, object]],
    *,
    event: str,
    generated: Iterable[np.ndarray],
    details: dict[str, object] | None = None,
) -> None:
    start = len(frames)
    frames.extend(generated)
    if len(frames) == start:
        raise ValueError(f"timeline event {event} emitted no frames")
    record: dict[str, object] = {
        "event": event,
        "start_frame": start,
        "end_frame": len(frames) - 1,
        "num_frames": len(frames) - start,
    }
    if details:
        record.update(details)
    timeline.append(record)


def _repeat_frame(frame: np.ndarray, count: int) -> list[np.ndarray]:
    return [frame.copy() for _ in range(count)]


def _hash_frames(frames: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(json.dumps(list(frames.shape), separators=(",", ":")).encode("ascii"))
    digest.update(np.ascontiguousarray(frames).tobytes())
    return digest.hexdigest()


def render_candidate_frames(scene: Scene) -> RenderBundle:
    no_holes = tuple(0.0 for _ in scene.punches)
    all_holes = tuple(1.0 for _ in scene.punches)
    input_frames: list[np.ndarray] = []
    input_timeline: list[dict[str, object]] = []

    initial = render_state(scene, from_stage=0, punch_progress=no_holes)
    _append_event(
        input_frames,
        input_timeline,
        event="initial_flat_hold",
        generated=_repeat_frame(initial, config.INITIAL_HOLD_FRAMES),
    )
    for fold_index, fold in enumerate(scene.folds):
        preview = render_state(
            scene,
            from_stage=fold_index,
            punch_progress=no_holes,
            active_fold=fold,
        )
        _append_event(
            input_frames,
            input_timeline,
            event="fold_crease_preview",
            generated=_repeat_frame(preview, config.CREASE_PREVIEW_FRAMES),
            details={"fold_index": fold_index},
        )
        motion = [
            render_state(
                scene,
                from_stage=fold_index,
                to_stage=fold_index + 1,
                progress=_smoothstep(frame / (config.FOLD_MOTION_FRAMES - 1)),
                punch_progress=no_holes,
                active_fold=fold,
            )
            for frame in range(config.FOLD_MOTION_FRAMES)
        ]
        _append_event(
            input_frames,
            input_timeline,
            event="fold_motion",
            generated=motion,
            details={"fold_index": fold_index},
        )
        folded = render_state(
            scene,
            from_stage=fold_index + 1,
            punch_progress=no_holes,
        )
        _append_event(
            input_frames,
            input_timeline,
            event="post_fold_hold",
            generated=_repeat_frame(folded, config.POST_FOLD_HOLD_FRAMES),
            details={"fold_index": fold_index},
        )

    progresses = [0.0 for _ in scene.punches]
    for punch_index, punch in enumerate(scene.punches):
        approach_frames = [
            render_state(
                scene,
                from_stage=scene.final_stage,
                punch_progress=tuple(progresses),
                punch_tool=(punch.folded_xy, frame / max(1, config.PUNCH_APPROACH_FRAMES)),
            )
            for frame in range(config.PUNCH_APPROACH_FRAMES)
        ]
        _append_event(
            input_frames,
            input_timeline,
            event="punch_approach",
            generated=approach_frames,
            details={"punch_index": punch_index},
        )
        punch_frames: list[np.ndarray] = []
        for frame in range(config.PUNCH_MOTION_FRAMES):
            progresses[punch_index] = (frame + 1) / config.PUNCH_MOTION_FRAMES
            punch_frames.append(
                render_state(
                    scene,
                    from_stage=scene.final_stage,
                    punch_progress=tuple(progresses),
                    punch_tool=(
                        punch.folded_xy,
                        0.35 + 0.65 * (frame + 1) / config.PUNCH_MOTION_FRAMES,
                    ),
                )
            )
        progresses[punch_index] = 1.0
        _append_event(
            input_frames,
            input_timeline,
            event="punch_motion",
            generated=punch_frames,
            details={"punch_index": punch_index},
        )
        punched = render_state(
            scene,
            from_stage=scene.final_stage,
            punch_progress=tuple(progresses),
        )
        _append_event(
            input_frames,
            input_timeline,
            event="post_punch_hold",
            generated=_repeat_frame(punched, config.POST_PUNCH_HOLD_FRAMES),
            details={"punch_index": punch_index},
        )

    final_folded = render_state(
        scene,
        from_stage=scene.final_stage,
        punch_progress=all_holes,
    )
    _append_event(
        input_frames,
        input_timeline,
        event="final_folded_punched_hold",
        generated=_repeat_frame(final_folded, config.INPUT_FINAL_HOLD_FRAMES),
    )

    target_frames: list[np.ndarray] = []
    target_timeline: list[dict[str, object]] = []
    _append_event(
        target_frames,
        target_timeline,
        event="continuation_boundary_hold",
        generated=_repeat_frame(final_folded, config.TARGET_INITIAL_HOLD_FRAMES),
    )
    for fold_index in reversed(range(scene.plan.fold_count)):
        fold = scene.folds[fold_index]
        preview = render_state(
            scene,
            from_stage=fold_index + 1,
            punch_progress=all_holes,
            active_fold=fold,
        )
        _append_event(
            target_frames,
            target_timeline,
            event="unfold_crease_preview",
            generated=_repeat_frame(preview, config.CREASE_PREVIEW_FRAMES),
            details={"fold_index": fold_index},
        )
        motion = [
            render_state(
                scene,
                from_stage=fold_index + 1,
                to_stage=fold_index,
                progress=_smoothstep(frame / (config.FOLD_MOTION_FRAMES - 1)),
                punch_progress=all_holes,
                active_fold=fold,
            )
            for frame in range(config.FOLD_MOTION_FRAMES)
        ]
        _append_event(
            target_frames,
            target_timeline,
            event="unfold_motion",
            generated=motion,
            details={"fold_index": fold_index},
        )
        unfolded = render_state(
            scene,
            from_stage=fold_index,
            punch_progress=all_holes,
        )
        _append_event(
            target_frames,
            target_timeline,
            event="post_unfold_hold",
            generated=_repeat_frame(unfolded, config.POST_FOLD_HOLD_FRAMES),
            details={"fold_index": fold_index},
        )

    final_flat = render_state(scene, from_stage=0, punch_progress=all_holes)
    _append_event(
        target_frames,
        target_timeline,
        event="final_flat_hole_pattern_hold",
        generated=_repeat_frame(final_flat, config.TARGET_FINAL_HOLD_FRAMES),
    )

    input_array = np.stack(input_frames)
    target_array = np.stack(target_frames)
    if input_array.shape[0] != config.input_frame_count(scene.plan):
        raise ValueError("Input timeline length disagrees with frozen media contract")
    if target_array.shape[0] != config.target_frame_count(scene.plan):
        raise ValueError("Target timeline length disagrees with frozen media contract")
    if not np.array_equal(input_array[-1], target_array[0]):
        raise ValueError("raw Target boundary frame does not equal final Input frame")
    boundary_sha = hashlib.sha256(np.ascontiguousarray(input_array[-1]).tobytes()).hexdigest()
    return RenderBundle(
        input_frames=input_array,
        target_frames=target_array,
        input_timeline=tuple(input_timeline),
        target_timeline=tuple(target_timeline),
        input_raw_frames_sha256=_hash_frames(input_array),
        target_raw_frames_sha256=_hash_frames(target_array),
        boundary_raw_frame_sha256=boundary_sha,
    )


def write_video(path: str | Path, frames: Iterable[np.ndarray]) -> None:
    writer = imageio_ffmpeg.write_frames(
        str(Path(path)),
        (config.WIDTH, config.HEIGHT),
        fps=config.FPS,
        codec="libx264",
        pix_fmt_in="rgb24",
        pix_fmt_out="yuv420p",
        quality=None,
        macro_block_size=16,
        ffmpeg_log_level="error",
        output_params=[
            "-qp",
            "0",
            "-preset",
            "medium",
            "-threads",
            "1",
            "-g",
            "1",
            "-bf",
            "0",
            "-map_metadata",
            "-1",
            "-movflags",
            "+faststart",
        ],
    )
    writer.send(None)
    try:
        for frame in frames:
            if frame.shape != (config.HEIGHT, config.WIDTH, 3) or frame.dtype != np.uint8:
                raise ValueError("video frame violates RGB media contract")
            writer.send(np.ascontiguousarray(frame).tobytes())
    finally:
        writer.close()


def read_video(path: str | Path) -> tuple[dict[str, object], np.ndarray]:
    reader = imageio_ffmpeg.read_frames(str(Path(path)), pix_fmt="rgb24")
    metadata = next(reader)
    frames: list[np.ndarray] = []
    try:
        for payload in reader:
            frame = np.frombuffer(payload, dtype=np.uint8)
            frames.append(frame.reshape((config.HEIGHT, config.WIDTH, 3)).copy())
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"decoded video has no frames: {path}")
    return metadata, np.stack(frames)


def _codec_metrics(expected: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    if expected.shape != observed.shape:
        raise ValueError(
            f"decoded frame shape mismatch: expected {expected.shape}, got {observed.shape}"
        )
    difference = expected.astype(np.float32) - observed.astype(np.float32)
    mse = float(np.mean(np.square(difference)))
    psnr = float("inf") if mse == 0.0 else 10.0 * math.log10((255.0**2) / mse)
    return {
        "mean_absolute_rgb": float(np.mean(np.abs(difference))),
        "maximum_absolute_rgb": float(np.max(np.abs(difference))),
        "psnr_db": psnr,
    }


def verify_decoded_media(sample_dir: str | Path, bundle: RenderBundle) -> dict[str, object]:
    root = Path(sample_dir)
    input_metadata, decoded_input = read_video(root / "input_video.mp4")
    target_metadata, decoded_target = read_video(root / "target_video.mp4")
    input_metrics = _codec_metrics(bundle.input_frames, decoded_input)
    target_metrics = _codec_metrics(bundle.target_frames, decoded_target)
    for role, metrics in (("input", input_metrics), ("target", target_metrics)):
        if metrics["psnr_db"] < 34.0:
            raise ValueError(f"{role} decoded PSNR is below 34 dB: {metrics}")
    if not np.array_equal(decoded_input[-1], decoded_target[0]):
        difference = np.abs(decoded_input[-1].astype(np.int16) - decoded_target[0].astype(np.int16))
        raise ValueError(
            "decoded continuation boundary is not exact: "
            f"max_abs={int(np.max(difference))}, mean_abs={float(np.mean(difference))}"
        )
    for role, metadata, expected_count in (
        ("input", input_metadata, len(bundle.input_frames)),
        ("target", target_metadata, len(bundle.target_frames)),
    ):
        size = tuple(int(value) for value in metadata.get("size", ()))
        if size != (config.WIDTH, config.HEIGHT):
            raise ValueError(f"{role} decoded dimensions drifted: {size}")
        fps = float(metadata.get("fps", 0.0))
        if abs(fps - config.FPS) > 1e-9:
            raise ValueError(f"{role} decoded FPS drifted: {fps}")
        actual = len(decoded_input) if role == "input" else len(decoded_target)
        if actual != expected_count:
            raise ValueError(f"{role} decoded frame count drifted: {actual}")
    return {
        "complete_decode": True,
        "input": input_metrics,
        "target": target_metrics,
        "boundary_frame_exact": True,
        "input_num_frames": len(decoded_input),
        "target_num_frames": len(decoded_target),
    }
