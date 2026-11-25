"""Deterministic temporally coherent rain-mask rendering for Task 405.

The particle model follows the non-adversarial rain setup published with
Distracting Downpour (ICCV 2023), the implementation lineage cited by
RobustSpring.  This module intentionally uses only the Python standard library
and emits a small raw grayscale mask stream for ffmpeg to composite.
"""

from __future__ import annotations

import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Iterator


MASK_WIDTH = 480
MASK_HEIGHT = 270
PARTICLE_COUNT = 3_000


def fitted_content_rect(
    source_width: int,
    source_height: int,
    canvas_width: int,
    canvas_height: int,
) -> tuple[int, int, int, int]:
    """Return a centered, mod-4 fit rectangle for letterbox preservation."""

    if min(source_width, source_height, canvas_width, canvas_height) <= 0:
        raise ValueError("source and canvas dimensions must be positive")
    if source_width * canvas_height >= canvas_width * source_height:
        content_width = canvas_width
        content_height = (
            (canvas_width * source_height + 2 * source_width)
            // (4 * source_width)
            * 4
        )
    else:
        content_height = canvas_height
        content_width = (
            (canvas_height * source_width + 2 * source_height)
            // (4 * source_height)
            * 4
        )
    if content_width <= 0 or content_height <= 0:
        raise ValueError("fitted content rectangle is empty")
    x = (canvas_width - content_width) // 2
    y = (canvas_height - content_height) // 2
    return x, y, content_width, content_height


@dataclass(frozen=True)
class RainParticle:
    """One persistent image-plane particle with sub-frame motion."""

    x: float
    y: float
    velocity_x: float
    velocity_y: float
    length: int
    width: int
    opacity: int
    phase: float


def particles_for_seed(
    seed: int,
    *,
    width: int = MASK_WIDTH,
    height: int = MASK_HEIGHT,
    particle_count: int = PARTICLE_COUNT,
) -> tuple[RainParticle, ...]:
    """Return a reproducible particle field without global RNG state."""

    if seed < 0:
        raise ValueError("seed must be non-negative")
    if width <= 0 or height <= 0 or particle_count <= 0:
        raise ValueError("mask dimensions and particle count must be positive")
    rng = random.Random(seed)
    particles = []
    for _ in range(particle_count):
        depth = rng.random()
        particles.append(
            RainParticle(
                x=rng.uniform(-width * 0.10, width * 1.10),
                y=rng.uniform(-height, height),
                velocity_x=rng.uniform(-0.72, -0.22) * (0.55 + depth),
                velocity_y=rng.uniform(5.4, 9.8) * (0.55 + depth),
                length=max(3, round(rng.uniform(6.5, 18.0) * (0.55 + depth))),
                width=1 if depth < 0.75 else 2,
                opacity=round(rng.uniform(78, 188) * (0.62 + 0.38 * depth)),
                phase=rng.random(),
            )
        )
    return tuple(particles)


def _paint_max(mask: bytearray, width: int, height: int, x: int, y: int, value: int) -> None:
    if 0 <= x < width and 0 <= y < height:
        offset = y * width + x
        if value > mask[offset]:
            mask[offset] = value


def render_mask_frame(
    particles: tuple[RainParticle, ...],
    frame_index: int,
    *,
    width: int = MASK_WIDTH,
    height: int = MASK_HEIGHT,
) -> bytes:
    """Render one deterministic mask; particle paths remain smooth over time."""

    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    mask = bytearray(width * height)
    wrap_width = width * 1.20
    wrap_height = height * 2.0
    for particle in particles:
        x = ((particle.x + particle.velocity_x * frame_index + width * 0.10) % wrap_width) - width * 0.10
        y = ((particle.y + particle.velocity_y * frame_index + height) % wrap_height) - height
        # Each streak trails opposite its motion.  A tapered mask avoids the
        # dotted appearance that hard-edged synthetic rain often produces.
        for step in range(particle.length):
            fraction = step / max(1, particle.length - 1)
            px = round(x - particle.velocity_x * fraction)
            py = round(y - particle.velocity_y * fraction)
            value = round(particle.opacity * (1.0 - 0.42 * fraction))
            _paint_max(mask, width, height, px, py, value)
            if particle.width == 2:
                _paint_max(mask, width, height, px + 1, py, value // 2)
    return bytes(mask)


def iter_mask_frames(
    seed: int,
    frame_count: int,
    *,
    width: int = MASK_WIDTH,
    height: int = MASK_HEIGHT,
    particle_count: int = PARTICLE_COUNT,
) -> Iterator[bytes]:
    """Yield a complete, reproducible rawvideo-compatible gray8 stream."""

    if frame_count <= 0:
        raise ValueError("frame_count must be positive")
    particles = particles_for_seed(
        seed,
        width=width,
        height=height,
        particle_count=particle_count,
    )
    for frame_index in range(frame_count):
        yield render_mask_frame(
            particles,
            frame_index,
            width=width,
            height=height,
        )


def write_mask_stream(
    destination: BinaryIO,
    *,
    seed: int,
    frame_count: int,
    width: int = MASK_WIDTH,
    height: int = MASK_HEIGHT,
    particle_count: int = PARTICLE_COUNT,
) -> None:
    """Write all frames to an already-open binary stream."""

    for frame in iter_mask_frames(
        seed,
        frame_count,
        width=width,
        height=height,
        particle_count=particle_count,
    ):
        destination.write(frame)


def render_rain_video(
    clean_video: Path,
    output_video: Path,
    *,
    seed: int,
    frame_count: int,
    fps: int,
    width: int,
    height: int,
    content_rect: tuple[int, int, int, int],
) -> None:
    """Composite rain only over the normalized clip's active picture area."""

    if not clean_video.is_file():
        raise ValueError(f"clean video is missing: {clean_video}")
    if output_video.exists():
        raise ValueError(f"refusing to overwrite rain video: {output_video}")
    x, y, content_width, content_height = content_rect
    if (
        x < 0
        or y < 0
        or content_width <= 0
        or content_height <= 0
        or x + content_width > width
        or y + content_height > height
    ):
        raise ValueError("content rectangle is outside the output canvas")
    duration = frame_count / fps
    filter_graph = (
        "[0:v]split=2[canvas][active];"
        f"[active]crop={content_width}:{content_height}:{x}:{y},"
        "eq=brightness=-0.025:saturation=0.92[base];"
        f"[1:v]scale={content_width}:{content_height}:flags=bicubic,"
        "gblur=sigma=0.55,format=gray[alpha];"
        f"color=c=0xd8e1e3:s={content_width}x{content_height}:r={fps}:d={duration:.9f}[ink];"
        "[ink][alpha]alphamerge[rain];"
        "[base][rain]overlay=shortest=1[wet];"
        f"[canvas][wet]overlay={x}:{y}:shortest=1,format=yuv420p[out]"
    )
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(clean_video),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "gray",
        "-s",
        f"{MASK_WIDTH}x{MASK_HEIGHT}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-filter_complex",
        filter_graph,
        "-map",
        "[out]",
        "-frames:v",
        str(frame_count),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "slow",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-profile:v",
        "high",
        "-level:v",
        "4.1",
        "-x264-params",
        "keyint=48:min-keyint=48:scenecut=0:open-gop=0",
        "-threads",
        "1",
        "-map_metadata",
        "-1",
        "-fflags",
        "+bitexact",
        "-flags:v",
        "+bitexact",
        "-movflags",
        "+faststart",
        str(output_video),
    ]
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert process.stdin is not None
    try:
        write_mask_stream(
            process.stdin,
            seed=seed,
            frame_count=frame_count,
        )
        process.stdin.close()
        stderr = process.stderr.read() if process.stderr is not None else b""
        return_code = process.wait()
    except BrokenPipeError:
        stderr = process.stderr.read() if process.stderr is not None else b""
        process.wait()
        raise RuntimeError(stderr.decode("utf-8", errors="replace")) from None
    if return_code != 0:
        raise RuntimeError(stderr.decode("utf-8", errors="replace"))
