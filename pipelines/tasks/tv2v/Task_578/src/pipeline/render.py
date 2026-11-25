"""Frame-aligned projection renderer with bounded decoder/encoder resources."""

import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .drawing import MAP, NAMES, SCHEMA, style


def inspect_video(path):
    import json

    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_streams",
            "-show_frames",
            "-show_entries",
            "stream=width,height,avg_frame_rate:frame=best_effort_timestamp_time",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    data = json.loads(result.stdout)
    stream = data["streams"][0]
    pts = [float(x["best_effort_timestamp_time"]) for x in data["frames"]]
    fps = Fraction(stream["avg_frame_rate"])
    if fps != 30 or len(pts) < 30:
        raise ValueError("Require native 30fps and at least one second / 30 frames")
    if any(abs(p - i / 30) > 0.00001 for i, p in enumerate(pts)):
        raise ValueError("Video presentation timestamps are not index/30")
    if (stream["width"], stream["height"]) != (1280, 720):
        raise ValueError("Unexpected source geometry; no implicit scaling")
    return {
        "width": stream["width"],
        "height": stream["height"],
        "fps": 30.0,
        "num_frames": len(pts),
    }


def load_points(path, frames):
    # Only the two numeric arrays are allowed. Pickle/object loading is disabled.
    if Path(path).stat().st_size > 64 * 1024 * 1024:
        raise ValueError("Annotation exceeds per-source memory bound")
    import zipfile

    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != ["frame_idxs.npy", "gtkps.npy"]:
            raise ValueError("Unexpected annotation members")
        if sum(x.file_size for x in archive.infolist()) > 128 * 1024 * 1024:
            raise ValueError("Expanded annotation exceeds memory bound")
    with np.load(path, allow_pickle=False) as data:
        points, indices = data["gtkps"], data["frame_idxs"]
    if points.dtype != np.float32 or indices.dtype != np.int64:
        raise ValueError("Unexpected annotation dtypes")
    if points.shape != (frames, 144, 3) or indices.shape != (frames,):
        raise ValueError("Annotation/video frame count mismatch")
    if not np.isfinite(points).all() or not np.array_equal(indices, np.arange(frames)):
        raise ValueError("Invalid coordinates or nonsequential frame indices")
    if not np.all(points[:, :, 2] == 1):
        raise ValueError("Unknown third-column semantics; expected homogeneous 1")
    if np.abs(points[:, :, :2]).max() > 1_000_000:
        raise ValueError("Projection coordinates exceed bounded drawing domain")
    return points


def overlay(image, points):
    """Retain the exact Owner-approved candidate drawing rules."""
    draw = ImageDraw.Draw(image)
    seen = set()
    for group, edges in SCHEMA["SMPLX_LIMBS"].items():
        for a, b in edges:
            ia, ib = MAP[a], MAP[b]
            edge = tuple(sorted((ia, ib)))
            if edge in seen:
                continue
            seen.add(edge)
            color, width = style(group, a, b)
            draw.line(
                [tuple(points[ia, :2]), tuple(points[ib, :2])], fill=color, width=width
            )
    omitted = 0
    for j, (x, y, _) in enumerate(points):
        if not (0 <= x < image.width and 0 <= y < image.height):
            omitted += 1
            continue
        name = NAMES[j]
        radius = 3 if j < 25 or 55 <= j < 66 else 1
        if j >= 76:
            color = (248, 250, 252)
        elif 25 <= j < 40 or 66 <= j < 71:
            color = (70, 255, 135)
        elif 40 <= j < 55 or 71 <= j < 76:
            color = (255, 100, 220)
        elif name.startswith("left"):
            color = (32, 216, 245)
        elif name.startswith("right"):
            color = (255, 117, 96)
        else:
            color = (255, 220, 50)
        draw.ellipse(
            (
                float(x) - radius,
                float(y) - radius,
                float(x) + radius,
                float(y) + radius,
            ),
            fill=color,
        )
    return omitted


def render(video, annotation, target):
    target = Path(target)
    if target.exists():
        raise FileExistsError(target)
    media = inspect_video(video)
    points = load_points(annotation, media["num_frames"])
    width, height = media["width"], media["height"]
    omitted = 0
    # Logs use temporary files so a failing decoder cannot fill a stderr pipe.
    with tempfile.TemporaryFile() as decode_log, tempfile.TemporaryFile() as encode_log:
        decoder = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-i",
                str(video),
                "-map",
                "0:v:0",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-threads",
                "1",
                "-",
            ],
            stdout=subprocess.PIPE,
            stderr=decode_log,
        )
        encoder = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                "30",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "2",
                "-preset",
                "medium",
                "-crf",
                "18",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(target),
            ],
            stdin=subprocess.PIPE,
            stderr=encode_log,
        )
        try:
            for frame in range(media["num_frames"]):
                raw = decoder.stdout.read(width * height * 3)
                if len(raw) != width * height * 3:
                    raise ValueError("Truncated source decode")
                image = Image.frombytes("RGB", (width, height), raw)
                omitted += overlay(image, points[frame])
                encoder.stdin.write(image.tobytes())
            if decoder.stdout.read(1):
                raise ValueError("Unexpected extra source frames")
            encoder.stdin.close()
            decoder.wait(timeout=60)
            encoder.wait(timeout=120)
            if decoder.returncode or encoder.returncode:
                decode_log.seek(0)
                encode_log.seek(0)
                raise ValueError(
                    (decode_log.read() + encode_log.read()).decode()[-4000:]
                )
        finally:
            for process in (decoder, encoder):
                if process.poll() is None:
                    process.kill()
                process.wait()
            decoder.stdout.close()
            if not encoder.stdin.closed:
                encoder.stdin.close()
    if inspect_video(target) != media:
        raise ValueError("Target geometry/timeline differs from source")
    return media, {
        "projected_joint_count": len(points) * 144,
        "offscreen_point_centers_omitted": omitted,
    }
