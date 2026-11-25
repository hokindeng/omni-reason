"""Pixel-exact RGB gesture rendering and lossless VP9-in-MP4 media."""

from __future__ import annotations

import math
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image

from .config import FPS, HEIGHT, SCREEN_FRAMES, TAIL_FRAMES, WIDTH, require_tap_target


def letterbox(raw, native_width, native_height):
    image = Image.frombytes("RGB", (native_width, native_height), raw)
    scale = min(WIDTH / native_width, HEIGHT / native_height)
    rw, rh = round(native_width * scale), round(native_height * scale)
    xpad, ypad = (WIDTH - rw) // 2, (HEIGHT - rh) // 2
    canvas = Image.new("RGB", (WIDTH, HEIGHT), (0, 0, 0))
    canvas.paste(image.resize((rw, rh), Image.Resampling.LANCZOS), (xpad, ypad))
    return np.array(canvas), {
        "native_width": native_width,
        "native_height": native_height,
        "resized_width": rw,
        "resized_height": rh,
        "x_padding": xpad,
        "y_padding": ypad,
    }


def transform_yx(point, geometry):
    if len(point) != 2 or not all(math.isfinite(v) and 0 <= v <= 1 for v in point):
        raise ValueError("invalid normalized source coordinate")
    y, x = point
    return (
        geometry["x_padding"] + x * geometry["resized_width"],
        geometry["y_padding"] + y * geometry["resized_height"],
    )


def overlay(current, row, geometry, frame_index):
    if not 0 <= frame_index < TAIL_FRAMES:
        raise ValueError("invalid tail frame")
    require_tap_target(row)
    start = transform_yx(row["yx_touch"], geometry)
    end = transform_yx(row["yx_lift"], geometry)
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    progress = (frame_index + 1) / TAIL_FRAMES
    # Analytic subpixel center; no integer coordinate substitution.
    radius = 8.0 + 26.0 * progress
    distance = np.hypot(xx - start[0], yy - start[1])
    stroke = np.minimum(np.abs(distance - radius), np.abs(distance - radius * 0.52))
    outer, inner = stroke <= 4.5, stroke <= 2.5
    result = current.copy()
    result[outer] = (12, 12, 12)
    result[inner] = (255, 210, 0)
    if not np.array_equal(result[~outer], current[~outer]):
        raise AssertionError("background mutated")
    return (
        result,
        outer,
        {"start_xy": list(start), "end_xy": list(end), "coordinate_error_pixels": 0.0},
    )


def frames(screens, row, geometry, target):
    for screen in screens:
        for _ in range(SCREEN_FRAMES):
            yield screen
    if target:
        for i in range(TAIL_FRAMES):
            yield overlay(screens[-1], row, geometry, i)[0]


def encode(path, video_frames):
    if path.exists():
        raise FileExistsError(path)
    executable = imageio_ffmpeg.get_ffmpeg_exe()
    command = [
        executable,
        "-v",
        "error",
        "-nostdin",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{WIDTH}x{HEIGHT}",
        "-r",
        str(FPS),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libvpx-vp9",
        "-lossless",
        "1",
        "-pix_fmt",
        "gbrp",
        "-colorspace",
        "rgb",
        "-color_range",
        "pc",
        "-threads",
        "1",
        "-row-mt",
        "0",
        "-deadline",
        "good",
        "-cpu-used",
        "5",
        "-g",
        "240",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        "-n",
        str(path),
    ]
    with subprocess.Popen(
        command, stdin=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        try:
            for frame in video_frames:
                process.stdin.write(
                    np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
                )
            process.stdin.close()
        except BaseException:
            process.kill()
            process.wait()
            raise
        error = process.stderr.read()
        if process.wait():
            raise RuntimeError(error.decode(errors="replace"))


def audit_decode(path, expected_frames):
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-v",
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
    frame_bytes = WIDTH * HEIGHT * 3
    count = 0
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        try:
            for expected in expected_frames:
                actual = process.stdout.read(frame_bytes)
                if len(actual) != frame_bytes or actual != expected.tobytes():
                    raise ValueError(
                        f"lossless RGB audit failed at frame {count}: {path.name}"
                    )
                count += 1
            if process.stdout.read(1):
                raise ValueError("unexpected extra decoded frame")
            error = process.stderr.read()
            if process.wait():
                raise ValueError(error.decode(errors="replace"))
        except BaseException:
            process.kill()
            process.wait()
            raise
    return {"decoded_frames": count, "every_rgb_pixel_exact": True}
