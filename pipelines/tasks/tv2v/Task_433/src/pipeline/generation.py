"""Fail-closed Gate B media generation for Task 433.

Only a marker-bound manifest accepted by ``verify_manifest_publication`` may
reach this module's formal entry point. The current committed source identity
contract is intentionally BLOCKED, so this implementation can be exercised by
synthetic tests but cannot manufacture a purported real SoccerNet sample.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import re
import shutil
import stat
import subprocess
from contextlib import closing
from fractions import Fraction
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable, Iterator, Mapping

import numpy as np
from PIL import Image, ImageFilter

from core.base import FULL_COMMIT, compute_sample_fingerprint, validate_metadata

from .config import (
    BITMAP_FONT_SCALE,
    DATASET_NAME,
    MARKER_RADIUS_PX,
    PIPELINE_NAME,
    PIPELINE_VERSION,
    PLAYBACK_FPS,
    PROMPT,
    RAW_ARCHIVES,
    TASK,
    VIDEO_SIZE,
    WINDOW_FRAMES,
)
from .contracts import REQUIRED_SAMPLE_FILES, validate_candidate
from .context import input_count, prompt_for, validate_context, input_bindings
from .render_contract import render_target_frame
from .source import (
    LoadedCandidateWindow,
    _window_member_inventory_sha256,
    load_candidate_window,
    scan_dataset,
    verify_manifest_publication,
)


ENCODE_CRF = 14
ENCODE_PRESET = "fast"
INPUT_MIN_PSNR_DB = 28.0
INPUT_MAX_MAE = 12.0
INPUT_MAX_LOCAL_ERROR = 40
TARGET_MIN_PSNR_DB = 31.0
TARGET_MAX_MAE = 6.0
TARGET_MAX_LOCAL_ERROR = 64
TARGET_MARKER_MAX_MAE = 22.0
TARGET_DISPLAY_GLYPH_MAX_MAE = 35.0
TARGET_DISPLAY_GLYPH_MAX_BLOCK_MAE = 64.0
PRECOMMIT_SAMPLE_FILES = REQUIRED_SAMPLE_FILES - {"metadata.json"}
_PROC_FD_PATH = re.compile(r"^/proc/self/fd/(\d+)(?:/|$)")


class GenerationError(RuntimeError):
    """A requested Task 433 sample cannot be materialized safely."""


def _plain_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _plain_json(nested) for key, nested in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain_json(nested) for nested in value]
    return value


def _executable(name: str) -> str:
    resolved = shutil.which(name)
    if resolved is None:
        raise GenerationError(f"required executable is unavailable: {name}")
    return resolved


def _path_pass_fds(path: Path) -> tuple[int, ...]:
    """Keep an explicitly bound ``/proc/self/fd`` path alive in a child."""

    match = _PROC_FD_PATH.match(os.fspath(path))
    if match is None:
        return ()
    descriptor = int(match.group(1))
    try:
        os.fstat(descriptor)
    except OSError as error:
        raise GenerationError(f"bound descriptor path is no longer open: {path}") from error
    return (descriptor,)


def _input_images(window: LoadedCandidateWindow) -> Iterator[Image.Image]:
    for ordinal, content in enumerate(window.input_frame_bytes or window.frame_bytes):
        try:
            with Image.open(io.BytesIO(content)) as source:
                source.load()
                if source.size != VIDEO_SIZE:
                    raise GenerationError(
                        f"input source frame {ordinal} changed geometry: {source.size}"
                    )
                converted = source.convert("RGB")
                try:
                    yield converted
                finally:
                    converted.close()
        except (OSError, SyntaxError) as error:
            raise GenerationError(
                f"cannot decode captured input source frame {ordinal}"
            ) from error


def _target_images(window: LoadedCandidateWindow) -> Iterator[Image.Image]:
    for public_rows in window.public_frames:
        rendered = render_target_frame(public_rows)
        try:
            yield rendered
        finally:
            rendered.close()


def encode_h264_video(
    frames: Iterable[Image.Image],
    output_path: Path,
    *,
    width: int,
    height: int,
    fps: int | float,
    expected_frames: int,
    ffmpeg: str | None = None,
    pass_fds: tuple[int, ...] = (),
) -> None:
    """Stream RGB frames into deterministic single-thread H.264/yuv420p MP4."""

    if min(width, height, expected_frames) <= 0 or float(fps) <= 0:
        raise GenerationError("invalid video encoding contract")
    if width % 2 or height % 2:
        raise GenerationError("yuv420p encoding requires even width and height")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        raise GenerationError(f"refusing to overwrite video: {output_path}")
    executable = ffmpeg or _executable("ffmpeg")
    command = [
        executable,
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-fflags",
        "+bitexact",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{width}x{height}",
        "-framerate",
        str(fps),
        "-i",
        "pipe:0",
        "-map_metadata",
        "-1",
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        ENCODE_PRESET,
        "-crf",
        str(ENCODE_CRF),
        "-bf",
        "0",
        "-pix_fmt",
        "yuv420p",
        "-flags:v",
        "+bitexact",
        "-fps_mode",
        "cfr",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    inherited_descriptors = tuple(sorted(set(pass_fds) | set(_path_pass_fds(output_path))))
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        pass_fds=inherited_descriptors,
    )
    count = 0
    try:
        if process.stdin is None or process.stderr is None:
            raise GenerationError("ffmpeg pipe setup failed")
        for frame in frames:
            if not isinstance(frame, Image.Image):
                raise GenerationError(f"frame {count} is not a PIL image")
            if frame.size != (width, height):
                raise GenerationError(
                    f"frame {count} geometry {frame.size} != {(width, height)}"
                )
            rgb = frame if frame.mode == "RGB" else frame.convert("RGB")
            try:
                process.stdin.write(rgb.tobytes())
            except BrokenPipeError as error:
                detail = process.stderr.read().decode("utf-8", errors="replace").strip()
                raise GenerationError(detail or "ffmpeg closed its input pipe") from error
            finally:
                if rgb is not frame:
                    rgb.close()
            count += 1
        process.stdin.close()
        detail = process.stderr.read().decode("utf-8", errors="replace").strip()
        return_code = process.wait()
        if return_code:
            raise GenerationError(detail or f"ffmpeg exited with status {return_code}")
        if count != expected_frames:
            raise GenerationError(
                f"encoder received {count} frames instead of {expected_frames}"
            )
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise GenerationError("ffmpeg did not create a non-empty MP4")
    except Exception:
        if process.poll() is None:
            process.kill()
            process.wait()
        # The pathname may have been replaced concurrently. Retain any partial
        # file as uncommitted residue instead of unlinking an inode that was
        # never opened by this process.
        raise
    finally:
        if process.stdin is not None and not process.stdin.closed:
            process.stdin.close()
        if process.stderr is not None:
            process.stderr.close()


def _ratio(value: str | None) -> float:
    if not value or value == "0/0":
        return 0.0
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError) as error:
        raise GenerationError(f"invalid ffprobe frame rate: {value!r}") from error


def probe_video(path: Path, *, ffprobe: str | None = None) -> dict[str, Any]:
    executable = ffprobe or _executable("ffprobe")
    result = subprocess.run(
        [
            executable,
            "-v",
            "error",
            "-count_frames",
            "-show_streams",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        pass_fds=_path_pass_fds(path),
    )
    if result.returncode:
        raise GenerationError(result.stderr.strip() or f"ffprobe failed for {path}")
    try:
        streams = json.loads(result.stdout).get("streams", [])
    except json.JSONDecodeError as error:
        raise GenerationError(f"ffprobe returned invalid JSON for {path}") from error
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    if len(streams) != 1 or len(video_streams) != 1:
        raise GenerationError(f"{path} must contain exactly one video stream and no others")
    stream = video_streams[0]
    frame_count_text = stream.get("nb_read_frames") or stream.get("nb_frames")
    try:
        frame_count = int(frame_count_text)
        width = int(stream["width"])
        height = int(stream["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise GenerationError(f"ffprobe omitted required media facts for {path}") from error
    return {
        "file": path.name,
        "width": width,
        "height": height,
        "fps": _ratio(stream.get("avg_frame_rate") or stream.get("r_frame_rate")),
        "num_frames": frame_count,
        "codec": stream.get("codec_name"),
        "pixel_format": stream.get("pix_fmt"),
    }


def decode_rgb_frames(
    path: Path,
    *,
    width: int,
    height: int,
    ffmpeg: str | None = None,
) -> Iterator[Image.Image]:
    """Yield every actually decoded RGB frame and reject truncated raw output."""

    executable = ffmpeg or _executable("ffmpeg")
    process = subprocess.Popen(
        [
            executable,
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=_path_pass_fds(path),
    )
    frame_bytes = width * height * 3
    completed = False
    try:
        if process.stdout is None or process.stderr is None:
            raise GenerationError("ffmpeg decoder pipe setup failed")
        while True:
            chunks = bytearray()
            while len(chunks) < frame_bytes:
                part = process.stdout.read(frame_bytes - len(chunks))
                if not part:
                    break
                chunks.extend(part)
            if not chunks:
                break
            if len(chunks) != frame_bytes:
                raise GenerationError(f"decoded partial RGB frame from {path}")
            yield Image.frombytes("RGB", (width, height), bytes(chunks))
        detail = process.stderr.read().decode("utf-8", errors="replace").strip()
        return_code = process.wait()
        completed = True
        if return_code:
            raise GenerationError(detail or f"ffmpeg decode failed for {path}")
    finally:
        if not completed and process.poll() is None:
            process.kill()
            process.wait()
        if process.stdout is not None:
            process.stdout.close()
        if process.stderr is not None:
            process.stderr.close()


def _frame_metrics(actual: Image.Image, expected: Image.Image) -> dict[str, float]:
    if actual.size != expected.size:
        raise GenerationError(
            f"decoded frame geometry {actual.size} != expected {expected.size}"
        )
    actual_array = np.asarray(actual.convert("RGB"), dtype=np.int16)
    expected_array = np.asarray(expected.convert("RGB"), dtype=np.int16)
    difference = np.abs(actual_array - expected_array)
    mae = float(difference.mean())
    mse = float(np.square(difference.astype(np.float32)).mean())
    psnr = math.inf if mse == 0 else 10.0 * math.log10((255.0**2) / mse)
    per_pixel = difference.max(axis=2).astype(np.uint8)
    local = Image.fromarray(per_pixel, mode="L").filter(ImageFilter.BoxBlur(radius=6))
    max_local = float(local.getextrema()[1])
    return {"mae": mae, "psnr_db": psnr, "max_local_error": max_local}


def _region_mae(actual: Image.Image, expected: Image.Image, box: tuple[int, int, int, int]) -> float:
    actual_array = np.asarray(actual.crop(box).convert("RGB"), dtype=np.int16)
    expected_array = np.asarray(expected.crop(box).convert("RGB"), dtype=np.int16)
    return float(np.abs(actual_array - expected_array).mean())


def _glyph_block_max_mae(
    actual: Image.Image,
    expected: Image.Image,
    box: tuple[int, int, int, int],
) -> float:
    """Measure each bitmap-font cell without diluting one changed stroke."""

    actual_array = np.asarray(actual.crop(box).convert("RGB"), dtype=np.int16)
    expected_array = np.asarray(expected.crop(box).convert("RGB"), dtype=np.int16)
    difference = np.abs(actual_array - expected_array)
    height, width, channels = difference.shape
    scale = BITMAP_FONT_SCALE
    if channels != 3 or height % scale or width % scale:
        raise GenerationError("display-ID glyph box is not aligned to its bitmap scale")
    cells = difference.reshape(
        height // scale,
        scale,
        width // scale,
        scale,
        channels,
    ).mean(axis=(1, 3, 4))
    return float(cells.max(initial=0.0))


def _input_color_roundtrip(expected: Image.Image) -> Image.Image:
    """Reference only the encoder's RGB -> yuv420p -> RGB conversion.

    No video encoder, actual decoded pixels, fitting or relaxed limits enter
    this reference. Two rawvideo processes force the intermediate subsampling.
    The same recorded FFmpeg build as generation is required.
    """

    width, height = expected.size
    if width % 2 or height % 2:
        raise GenerationError("yuv420p reference requires even dimensions")
    ffmpeg = _executable("ffmpeg")

    def convert(data: bytes, source_format: str, target_format: str) -> bytes:
        command = [
            ffmpeg, "-v", "error", "-nostdin", "-threads", "1",
            "-filter_threads", "1", "-f", "rawvideo", "-pixel_format", source_format,
            "-video_size", f"{width}x{height}", "-i", "pipe:0",
            "-frames:v", "1", "-pix_fmt", target_format,
            "-threads", "1", "-f", "rawvideo", "pipe:1",
        ]
        try:
            result = subprocess.run(command, input=data, capture_output=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as error:
            raise GenerationError("input color reference conversion failed") from error
        if result.returncode:
            raise GenerationError("input color reference conversion failed")
        return result.stdout

    yuv = convert(expected.convert("RGB").tobytes(), "rgb24", "yuv420p")
    if len(yuv) != width * height * 3 // 2:
        raise GenerationError("input color reference has an invalid yuv420p size")
    rgb = convert(yuv, "yuv420p", "rgb24")
    if len(rgb) != width * height * 3:
        raise GenerationError("input color reference has an invalid RGB size")
    return Image.frombytes("RGB", expected.size, rgb)


def compare_decoded_input_frame(
    actual: Image.Image,
    expected: Image.Image,
    *,
    frame_index: int,
) -> dict[str, float]:
    """Keep RGB quality limits; distinguish chroma subsampling from corruption."""

    metrics = _frame_metrics(actual, expected)
    if metrics["psnr_db"] < INPUT_MIN_PSNR_DB or metrics["mae"] > INPUT_MAX_MAE:
        raise GenerationError(
            f"input decoded frame {frame_index} does not match its JPEG: {metrics}"
        )
    if metrics["max_local_error"] > INPUT_MAX_LOCAL_ERROR:
        reference = _input_color_roundtrip(expected)
        baseline = _frame_metrics(reference, expected)
        residual = _frame_metrics(actual, reference)
        metrics.update(
            color_reference_local_error=baseline["max_local_error"],
            color_residual_local_error=residual["max_local_error"],
            color_residual_mae=residual["mae"],
            color_residual_psnr_db=residual["psnr_db"],
        )
        # Compare codec damage with the source-only RGB -> yuv420p -> RGB
        # reference. Chroma subsampling and codec errors can jointly cross the
        # raw-RGB local limit even when neither does so individually. The raw
        # global limits and every residual limit remain unchanged; actual
        # decoded pixels never enter construction of the reference.
        if (residual["max_local_error"] > INPUT_MAX_LOCAL_ERROR
                or residual["mae"] > INPUT_MAX_MAE
                or residual["psnr_db"] < INPUT_MIN_PSNR_DB):
            raise GenerationError(
                f"input decoded frame {frame_index} does not match its JPEG: {metrics}"
            )
    return metrics


def _display_glyph_box(row: Mapping[str, Any]) -> tuple[int, int, int, int]:
    text = str(row["display_id"])
    width = (3 * len(text) + len(text) - 1) * BITMAP_FONT_SCALE
    height = 5 * BITMAP_FONT_SCALE
    left = int(row["pixel_x"]) - width // 2
    top = int(row["pixel_y"]) - height // 2
    return left, top, left + width, top + height


def compare_decoded_target_frame(
    actual: Image.Image,
    expected: Image.Image,
    public_rows: Iterable[Mapping[str, Any]],
    *,
    frame_index: int,
) -> dict[str, float]:
    """Check one decoded Target frame globally and around every official marker."""

    metrics = _frame_metrics(actual, expected)
    if metrics["psnr_db"] < TARGET_MIN_PSNR_DB or metrics["mae"] > TARGET_MAX_MAE:
        raise GenerationError(
            f"target decoded frame {frame_index} differs from the frozen raster: {metrics}"
        )
    if metrics["max_local_error"] > TARGET_MAX_LOCAL_ERROR:
        raise GenerationError(
            f"target decoded frame {frame_index} has an unexpected local artifact: {metrics}"
        )
    width, height = actual.size
    for row in public_rows:
        x = int(row["pixel_x"])
        y = int(row["pixel_y"])
        radius = MARKER_RADIUS_PX + 4
        marker_box = (
            max(0, x - radius),
            max(0, y - radius),
            min(width, x + radius + 1),
            min(height, y + radius + 1),
        )
        marker_mae = _region_mae(actual, expected, marker_box)
        if marker_mae > TARGET_MARKER_MAX_MAE:
            raise GenerationError(
                f"target decoded frame {frame_index} marker {row['display_id']} "
                f"does not match its official position/style: mae={marker_mae:.3f}"
            )
        # A small text overlay can evade whole-frame averages. Compare every
        # 2x2 cell in the marker interior against the plain-circle reference.
        interior = (x - 8, y - 8, x + 8, y + 8)
        interior_error = _glyph_block_max_mae(actual, expected, interior)
        if interior_error > TARGET_DISPLAY_GLYPH_MAX_BLOCK_MAE:
            raise GenerationError(
                f"target decoded frame {frame_index} has unexpected marker text/style: "
                f"max_cell_mae={interior_error:.3f}"
            )

    return metrics


def _compare_decoded_sequence(
    path: Path,
    expected_frames: Iterable[Image.Image],
    *,
    role: str,
    frame_count: int = WINDOW_FRAMES,
    public_frames: tuple[tuple[Mapping[str, Any], ...], ...] | None = None,
) -> dict[str, Any]:
    with closing(
        decode_rgb_frames(path, width=VIDEO_SIZE[0], height=VIDEO_SIZE[1])
    ) as decoded:
        observed_count = 0
        minimum_psnr = math.inf
        maximum_mae = 0.0
        maximum_local = 0.0
        color_reference_frames = []
        for frame_index, expected in enumerate(expected_frames):
            try:
                actual = next(decoded)
            except StopIteration as error:
                expected.close()
                raise GenerationError(
                    f"{role} decoded only {frame_index} frames; expected {frame_count}"
                ) from error
            try:
                if role == "target":
                    if public_frames is None:
                        raise GenerationError("target decoder oracle has no public frame authority")
                    metrics = compare_decoded_target_frame(
                        actual,
                        expected,
                        public_frames[frame_index],
                        frame_index=frame_index,
                    )
                else:
                    metrics = compare_decoded_input_frame(
                        actual,
                        expected,
                        frame_index=frame_index,
                    )
                if "color_residual_local_error" in metrics:
                    color_reference_frames.append({"frame_index": frame_index, **metrics})
                minimum_psnr = min(minimum_psnr, metrics["psnr_db"])
                maximum_mae = max(maximum_mae, metrics["mae"])
                maximum_local = max(maximum_local, metrics["max_local_error"])
                observed_count += 1
            finally:
                actual.close()
                expected.close()
        try:
            extra = next(decoded)
        except StopIteration:
            extra = None
        if extra is not None:
            extra.close()
            raise GenerationError(f"{role} decoded more than {frame_count} frames")
        if observed_count != frame_count:
            raise GenerationError(f"{role} expected exactly {frame_count} decoded frames")
        return {
            "frames": observed_count,
            "minimum_psnr_db": minimum_psnr,
            "maximum_mae": maximum_mae,
            "maximum_local_error": maximum_local,
            "color_reference_frames": color_reference_frames,
        }


def validate_decoded_input(path: Path, window: LoadedCandidateWindow) -> dict[str, Any]:
    return _compare_decoded_sequence(path, _input_images(window), role="input", frame_count=input_count(window))


def validate_decoded_target(path: Path, window: LoadedCandidateWindow) -> dict[str, Any]:
    return _compare_decoded_sequence(
        path,
        _target_images(window),
        role="target",
        public_frames=window.public_frames,
    )


def _assert_safe_metadata(value: Any, *, key: str = "metadata") -> None:
    if isinstance(value, Mapping):
        for nested_key, nested in value.items():
            lowered = str(nested_key).lower()
            if lowered in {"track_id", "raw_track_id", "source_track_id"}:
                raise GenerationError("raw SoccerNet track IDs are forbidden from metadata")
            _assert_safe_metadata(nested, key=str(nested_key))
    elif isinstance(value, (list, tuple)):
        for nested in value:
            _assert_safe_metadata(nested, key=key)
    elif isinstance(value, str):
        if value.startswith(("/", "file://")):
            raise GenerationError(f"local path leaked into {key}")


def _validate_loaded_window(window: LoadedCandidateWindow) -> dict[str, Any]:
    row = _plain_json(window.candidate)
    validate_candidate(row)
    bindings = (
        len(window.frame_relative_paths),
        len(window.frame_bytes),
        len(window.frame_sha256),
        len(window.public_frames),
    )
    if bindings != (WINDOW_FRAMES,) * 4:
        raise GenerationError(f"recaptured source window bindings are incomplete: {bindings}")
    for offset, (relative_path, content, digest) in enumerate(
        zip(
            window.frame_relative_paths,
            window.frame_bytes,
            window.frame_sha256,
            strict=True,
        )
    ):
        path = PurePosixPath(relative_path)
        basename = f"{row['start_frame_index'] + offset + 1:06d}.jpg"
        accepted = {
            PurePosixPath(row["split"], row["sequence"], basename),
            PurePosixPath(row["split"], row["sequence"], "img1", basename),
        }
        if path.is_absolute() or ".." in path.parts or path not in accepted:
            raise GenerationError(f"unsafe or mismatched source frame binding: {relative_path!r}")
        if not isinstance(content, bytes) or not content:
            raise GenerationError(f"captured source frame {offset} is empty")
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise GenerationError(f"captured source frame {offset} has an invalid SHA-256")
        if hashlib.sha256(content).hexdigest() != digest:
            raise GenerationError(f"captured source frame {offset} SHA-256 is inconsistent")
    if (
        window.frame_relative_paths[0] != row["first_frame"]
        or window.frame_relative_paths[-1] != row["last_frame"]
    ):
        raise GenerationError("recaptured source frame endpoints differ from the candidate")
    frame_inventory = _window_member_inventory_sha256(
        [
            {"path": path, "sha256": digest}
            for path, digest in zip(
                window.frame_relative_paths,
                window.frame_sha256,
                strict=True,
            )
        ]
    )
    if frame_inventory != row["frame_member_inventory_sha256"]:
        raise GenerationError("recaptured source frame inventory differs from the candidate")

    public = _plain_json(window.public_frames)
    visible_digest = hashlib.sha256(
        json.dumps(public, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if visible_digest != row["canonical_visible_state_sha256"]:
        raise GenerationError("recaptured public Target digest differs from the candidate")
    if sum(len(frame) for frame in public) != row["person_annotation_rows"]:
        raise GenerationError("recaptured public Target row count differs from the candidate")
    display_ids = {
        int(visible["display_id"])
        for frame in public
        for visible in frame
    }
    if len(display_ids) != row["canonical_display_track_count"]:
        raise GenerationError("recaptured public Target identity count differs from the candidate")
    _assert_safe_metadata(public)
    try:
        validate_context(window)
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    return row


def _logical_sections(window: LoadedCandidateWindow) -> tuple[dict[str, Any], dict[str, Any]]:
    row = _validate_loaded_window(window)
    frame_bindings = [
        {"path": relative_path, "sha256": digest}
        for relative_path, digest in zip(
            window.frame_relative_paths,
            window.frame_sha256,
            strict=True,
        )
    ]
    source = {
        "dataset": DATASET_NAME,
        "split": row["split"],
        "sample_id": row["logical_source_id"],
        "uri": RAW_ARCHIVES[row["split"]]["uri"],
    }
    optional = {
        "source_archive": dict(RAW_ARCHIVES[row["split"]]),
        "canonical_display_track_count": row["canonical_display_track_count"],
        "canonical_visible_state_sha256": row["canonical_visible_state_sha256"],
        "end_frame_index_exclusive": row["end_frame_index_exclusive"],
        "frame_bindings": frame_bindings,
        "label_path": row["label_path"],
        "label_sha256": row["label_sha256"],
        "person_annotation_rows": row["person_annotation_rows"],
        "sequence": row["sequence"],
        "start_frame_index": row["start_frame_index"],
        "render_contract_sha256": row["render_contract_sha256"],
        "window_index": row["window_index"],
    }
    if window.input_frame_bytes:
        optional["input_frame_bindings"] = input_bindings(window)
        # Target bounds are already sample-specific fields above. The complete
        # Input bindings and exact per-window Prompt give this version a new
        # logical identity; pipeline.version alone does not change identity.
        optional["prompt_sha256"] = hashlib.sha256(prompt_for(window).encode()).hexdigest()
    # Prompt conditioning changes logical identity even when video bytes are reused.
    optional["prompt_sha256"] = hashlib.sha256((prompt_for(window).rstrip() + "\n").encode()).hexdigest()
    if not window.input_frame_bytes:
        from .team_prompt import binding_for
        optional["team_kit_binding"] = binding_for(row["logical_source_id"], row["label_sha256"])
    _assert_safe_metadata(source)
    _assert_safe_metadata(optional)
    return source, optional


def build_metadata(
    window: LoadedCandidateWindow,
    *,
    input_probe: Mapping[str, Any],
    target_probe: Mapping[str, Any],
    commit: str,
) -> dict[str, Any]:
    if FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("pipeline commit must be a full lowercase 40-character SHA")
    source, optional = _logical_sections(window)
    media_keys = ("file", "width", "height", "fps", "num_frames")
    metadata = {
        "schema_version": "1.2",
        "sample_id": str(window.candidate["sample_id"]),
        "task": dict(TASK),
        "source": source,
        "media": {
            "input": {key: input_probe[key] for key in media_keys},
            "target": {key: target_probe[key] for key in media_keys},
        },
        "pipeline": {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": ""},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=metadata["sample_id"],
        expected_commit=commit,
        require_1_2=True,
    )
    _assert_safe_metadata(metadata)
    return metadata


def _validate_probe(observed: Mapping[str, Any], *, role: str, frame_count: int = WINDOW_FRAMES) -> None:
    if observed["file"] != f"{role}_video.mp4":
        raise GenerationError(f"{role} video filename is not canonical")
    if (observed["width"], observed["height"]) != VIDEO_SIZE:
        raise GenerationError(f"{role} video dimensions are wrong: {observed}")
    if abs(float(observed["fps"]) - float(PLAYBACK_FPS)) > 1e-9:
        raise GenerationError(f"{role} video FPS is wrong: {observed['fps']}")
    if observed["num_frames"] != frame_count:
        raise GenerationError(f"{role} video must contain exactly {frame_count} frames")
    if observed["codec"] != "h264" or observed["pixel_format"] != "yuv420p":
        raise GenerationError(f"{role} video must be H.264/yuv420p")


ProbeFunction = Callable[[Path], Mapping[str, Any]]
DecodedValidator = Callable[[Path, LoadedCandidateWindow], Mapping[str, Any]]


def validate_sample_directory(
    directory: Path,
    window: LoadedCandidateWindow,
    *,
    expected_commit: str,
    probe: ProbeFunction = probe_video,
    input_decoder_oracle: DecodedValidator = validate_decoded_input,
    target_decoder_oracle: DecodedValidator = validate_decoded_target,
    require_directory_name: bool = True,
    directory_fd: int | None = None,
    directory_entry_name: str | None = None,
) -> dict[str, Any]:
    owned_directory_fd: int | None = None
    if directory_fd is None:
        owned_directory_fd, directory_identity = _open_bound_directory(directory)
        directory_fd = owned_directory_fd
    else:
        opened = os.fstat(directory_fd)
        if not stat.S_ISDIR(opened.st_mode):
            raise GenerationError(f"sample path is not an ordinary directory: {directory}")
        directory_identity = _directory_identity(opened)

    files: dict[str, tuple[int, tuple[int, int, int, int, int, int]]] = {}
    try:
        entry_names = set(os.listdir(directory_fd))
        if "metadata.json" not in entry_names and entry_names <= PRECOMMIT_SAMPLE_FILES:
            raise GenerationError(
                "sample directory is uncommitted: metadata.json is absent"
            )
        if entry_names != REQUIRED_SAMPLE_FILES:
            raise GenerationError(
                f"four-file contract mismatch: {sorted(entry_names)}"
            )
        for name in sorted(entry_names):
            files[name] = _open_bound_regular_at(directory_fd, name)

        try:
            metadata = json.loads(
                _read_bound_regular(*files["metadata.json"]).decode(
                    "utf-8", errors="strict"
                )
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GenerationError("metadata.json is not valid UTF-8 JSON") from error
        sample_id = str(window.candidate["sample_id"])
        validate_metadata(
            metadata,
            sample_id=sample_id,
            expected_commit=expected_commit,
            require_1_2=True,
        )
        observed_directory_name = directory_entry_name or directory.name
        if require_directory_name and observed_directory_name != sample_id:
            raise GenerationError("sample directory name does not match the candidate ID")
        try:
            prompt = _read_bound_regular(*files["prompt.txt"]).decode(
                "utf-8", errors="strict"
            )
        except UnicodeDecodeError as error:
            raise GenerationError("prompt.txt is not valid UTF-8") from error
        if prompt != prompt_for(window).rstrip() + "\n":
            raise GenerationError("prompt.txt does not match the frozen exact Prompt")
        source, optional = _logical_sections(window)
        expected_pipeline = {
            "name": PIPELINE_NAME,
            "version": PIPELINE_VERSION,
            "commit": expected_commit,
        }
        if (
            metadata["task"] != dict(TASK)
            or metadata["source"] != source
            or metadata["optional"] != optional
            or metadata["pipeline"] != expected_pipeline
        ):
            raise GenerationError(
                "sample metadata does not match the recaptured source identity "
                "or frozen pipeline provenance"
            )
        _assert_safe_metadata(metadata)

        for role, oracle in (
            ("input", input_decoder_oracle),
            ("target", target_decoder_oracle),
        ):
            name = f"{role}_video.mp4"
            media_path = _bound_fd_path(files[name][0])
            observed = dict(probe(media_path))
            # The descriptor path names the already-open canonical entry; expose
            # the four-file contract name rather than the numeric procfs leaf.
            observed["file"] = name
            _validate_probe(observed, role=role, frame_count=input_count(window) if role == "input" else WINDOW_FRAMES)
            declared = metadata["media"][role]
            for key in ("file", "width", "height", "fps", "num_frames"):
                if observed[key] != declared[key]:
                    raise GenerationError(f"{role} {key} differs from metadata")
            oracle(media_path, window)

        for name, (descriptor, identity) in files.items():
            _assert_bound_regular_at(directory_fd, name, descriptor, identity)
        if _directory_identity(os.fstat(directory_fd)) != directory_identity:
            raise GenerationError("sample directory inode changed during validation")
        if owned_directory_fd is not None:
            _assert_bound_directory(directory_fd, directory, directory_identity)
        return metadata
    finally:
        for descriptor, _identity in files.values():
            os.close(descriptor)
        if owned_directory_fd is not None:
            os.close(owned_directory_fd)


def _directory_identity(metadata: os.stat_result) -> tuple[int, int, int]:
    return metadata.st_dev, metadata.st_ino, metadata.st_mode


def _regular_identity(
    metadata: os.stat_result,
) -> tuple[int, int, int, int, int, int]:
    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_mode,
        metadata.st_size,
        metadata.st_mtime_ns,
        metadata.st_ctime_ns,
    )


def _bound_fd_path(descriptor: int) -> Path:
    path = Path(f"/proc/self/fd/{descriptor}")
    try:
        os.fstat(descriptor)
        os.readlink(path)
    except OSError as error:
        raise GenerationError("descriptor-bound publication requires Linux procfs") from error
    return path


def _open_bound_directory(path: Path) -> tuple[int, tuple[int, int, int]]:
    if not hasattr(os, "O_DIRECTORY") or not hasattr(os, "O_NOFOLLOW"):
        raise GenerationError(
            "descriptor-bound sample commit requires O_DIRECTORY and O_NOFOLLOW"
        )
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        before = os.stat(path, follow_symlinks=False)
        descriptor = os.open(path, flags)
        opened = os.fstat(descriptor)
        after = os.stat(path, follow_symlinks=False)
    except OSError as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise GenerationError(f"cannot bind sample directory: {path}") from error
    identity = _directory_identity(opened)
    if (
        not stat.S_ISDIR(before.st_mode)
        or _directory_identity(before) != identity
        or _directory_identity(after) != identity
    ):
        os.close(descriptor)
        raise GenerationError(f"directory identity changed while binding: {path}")
    return descriptor, identity


def _open_bound_directory_at(
    parent_fd: int,
    name: str,
) -> tuple[int, tuple[int, int, int]]:
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    try:
        before = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
        descriptor = os.open(name, flags, dir_fd=parent_fd)
        opened = os.fstat(descriptor)
        after = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise GenerationError(f"cannot bind sample directory entry: {name}") from error
    identity = _directory_identity(opened)
    if (
        not stat.S_ISDIR(before.st_mode)
        or _directory_identity(before) != identity
        or _directory_identity(after) != identity
    ):
        os.close(descriptor)
        raise GenerationError(f"sample directory entry changed while binding: {name}")
    return descriptor, identity


def _assert_bound_directory(
    descriptor: int,
    path: Path,
    expected_identity: tuple[int, int, int],
) -> None:
    try:
        opened = os.fstat(descriptor)
        named = os.stat(path, follow_symlinks=False)
    except OSError as error:
        raise GenerationError(f"directory identity changed after validation: {path}") from error
    if (
        not stat.S_ISDIR(opened.st_mode)
        or _directory_identity(opened) != expected_identity
        or _directory_identity(named) != expected_identity
    ):
        raise GenerationError(f"directory identity changed after validation: {path}")


def _assert_directory_entry(
    parent_fd: int,
    name: str,
    expected_identity: tuple[int, int, int],
) -> None:
    try:
        named = os.stat(name, dir_fd=parent_fd, follow_symlinks=False)
    except OSError as error:
        raise GenerationError(f"sample directory entry changed during commit: {name}") from error
    if (
        not stat.S_ISDIR(named.st_mode)
        or _directory_identity(named) != expected_identity
    ):
        raise GenerationError(f"sample directory entry changed during commit: {name}")


def _open_bound_regular_at(
    directory_fd: int,
    name: str,
) -> tuple[int, tuple[int, int, int, int, int, int]]:
    flags = os.O_RDONLY | os.O_NOFOLLOW
    try:
        before = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
        descriptor = os.open(name, flags, dir_fd=directory_fd)
        opened = os.fstat(descriptor)
        after = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as error:
        if "descriptor" in locals():
            os.close(descriptor)
        raise GenerationError(
            f"required sample file is not non-empty regular data: {name}"
        ) from error
    identity = _regular_identity(opened)
    if (
        not stat.S_ISREG(before.st_mode)
        or opened.st_size <= 0
        or _regular_identity(before) != identity
        or _regular_identity(after) != identity
    ):
        os.close(descriptor)
        raise GenerationError(
            f"required sample file is not non-empty regular data: {name}"
        )
    return descriptor, identity


def _assert_bound_regular_at(
    directory_fd: int,
    name: str,
    descriptor: int,
    expected_identity: tuple[int, int, int, int, int, int],
) -> None:
    try:
        opened = os.fstat(descriptor)
        named = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except OSError as error:
        raise GenerationError(f"sample file changed during validation: {name}") from error
    if (
        not stat.S_ISREG(opened.st_mode)
        or _regular_identity(opened) != expected_identity
        or _regular_identity(named) != expected_identity
    ):
        raise GenerationError(f"sample file changed during validation: {name}")


def _read_bound_regular(
    descriptor: int,
    expected_identity: tuple[int, int, int, int, int, int],
) -> bytes:
    size = expected_identity[3]
    content = bytearray()
    offset = 0
    while offset < size:
        block = os.pread(descriptor, min(1024 * 1024, size - offset), offset)
        if not block:
            raise GenerationError("sample file changed while reading")
        content.extend(block)
        offset += len(block)
    if _regular_identity(os.fstat(descriptor)) != expected_identity:
        raise GenerationError("sample file changed while reading")
    return bytes(content)


def _write_create_only_at(
    directory_fd: int,
    name: str,
    content: bytes,
) -> None:
    if name not in REQUIRED_SAMPLE_FILES or not content:
        raise GenerationError(f"invalid create-only sample payload: {name}")
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | os.O_NOFOLLOW
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(name, flags, 0o644, dir_fd=directory_fd)
    try:
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise GenerationError(f"short write for sample payload: {name}")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_bound_payload(
    directory_fd: int,
    name: str,
    expected: bytes,
    *,
    mismatch: str,
) -> None:
    descriptor, identity = _open_bound_regular_at(directory_fd, name)
    try:
        if _read_bound_regular(descriptor, identity) != expected:
            raise GenerationError(mismatch)
        _assert_bound_regular_at(directory_fd, name, descriptor, identity)
    finally:
        os.close(descriptor)


def _validate_bound_video(
    directory_fd: int,
    name: str,
    window: LoadedCandidateWindow,
    *,
    role: str,
    probe: ProbeFunction,
    oracle: DecodedValidator,
) -> dict[str, Any]:
    descriptor, identity = _open_bound_regular_at(directory_fd, name)
    try:
        path = _bound_fd_path(descriptor)
        observed = dict(probe(path))
        observed["file"] = name
        _validate_probe(observed, role=role, frame_count=input_count(window) if role == "input" else WINDOW_FRAMES)
        oracle(path, window)
        _assert_bound_regular_at(directory_fd, name, descriptor, identity)
        return observed
    finally:
        os.close(descriptor)


EncoderFunction = Callable[..., None]


def write_sample(
    window: LoadedCandidateWindow,
    output_root: Path,
    *,
    commit: str,
    encoder: EncoderFunction = encode_h264_video,
    probe: ProbeFunction = probe_video,
    input_decoder_oracle: DecodedValidator = validate_decoded_input,
    target_decoder_oracle: DecodedValidator = validate_decoded_target,
) -> tuple[str, Path]:
    """Create or resume one descriptor-bound directory and commit metadata last."""

    if FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("pipeline commit must be a full lowercase 40-character SHA")
    row = _validate_loaded_window(window)
    output_root = Path(os.path.abspath(os.fspath(output_root)))
    output_root.mkdir(parents=True, exist_ok=True)
    root_fd, root_identity = _open_bound_directory(output_root)
    destination = output_root / row["sample_id"]
    validation_arguments = {
        "expected_commit": commit,
        "probe": probe,
        "input_decoder_oracle": input_decoder_oracle,
        "target_decoder_oracle": target_decoder_oracle,
    }
    sample_name = str(row["sample_id"])
    destination_fd = -1
    try:
        try:
            os.mkdir(sample_name, mode=0o700, dir_fd=root_fd)
        except FileExistsError:
            pass
        destination_fd, destination_identity = _open_bound_directory_at(
            root_fd,
            sample_name,
        )
        _assert_bound_directory(root_fd, output_root, root_identity)
        _assert_directory_entry(root_fd, sample_name, destination_identity)

        entry_names = set(os.listdir(destination_fd))
        if "metadata.json" in entry_names:
            validate_sample_directory(
                destination,
                window,
                directory_fd=destination_fd,
                directory_entry_name=sample_name,
                **validation_arguments,
            )
            _assert_directory_entry(root_fd, sample_name, destination_identity)
            _assert_bound_directory(root_fd, output_root, root_identity)
            return "skipped", destination
        if not entry_names <= PRECOMMIT_SAMPLE_FILES:
            raise GenerationError(
                "uncommitted sample directory contains unexpected entries: "
                f"{sorted(entry_names - PRECOMMIT_SAMPLE_FILES)}"
            )

        bound_directory = _bound_fd_path(destination_fd)
        video_contract = {
            "width": VIDEO_SIZE[0],
            "height": VIDEO_SIZE[1],
            "fps": PLAYBACK_FPS,
            "expected_frames": WINDOW_FRAMES,
            "pass_fds": (destination_fd,),
        }
        prompt_bytes = (prompt_for(window).rstrip() + "\n").encode("utf-8")
        if "prompt.txt" in entry_names:
            _validate_bound_payload(
                destination_fd,
                "prompt.txt",
                prompt_bytes,
                mismatch="prompt.txt does not match the frozen exact Prompt",
            )
        input_probe = (
            _validate_bound_video(
                destination_fd,
                "input_video.mp4",
                window,
                role="input",
                probe=probe,
                oracle=input_decoder_oracle,
            )
            if "input_video.mp4" in entry_names
            else None
        )
        target_probe = (
            _validate_bound_video(
                destination_fd,
                "target_video.mp4",
                window,
                role="target",
                probe=probe,
                oracle=target_decoder_oracle,
            )
            if "target_video.mp4" in entry_names
            else None
        )

        if input_probe is None:
            encoder(
                _input_images(window),
                bound_directory / "input_video.mp4",
                **{**video_contract, "expected_frames": input_count(window)},
            )
            input_probe = _validate_bound_video(
                destination_fd,
                "input_video.mp4",
                window,
                role="input",
                probe=probe,
                oracle=input_decoder_oracle,
            )

        if target_probe is None:
            encoder(
                _target_images(window),
                bound_directory / "target_video.mp4",
                **video_contract,
            )
            target_probe = _validate_bound_video(
                destination_fd,
                "target_video.mp4",
                window,
                role="target",
                probe=probe,
                oracle=target_decoder_oracle,
            )

        if "prompt.txt" not in entry_names:
            _write_create_only_at(destination_fd, "prompt.txt", prompt_bytes)
            _validate_bound_payload(
                destination_fd,
                "prompt.txt",
                prompt_bytes,
                mismatch="prompt.txt does not match the frozen exact Prompt",
            )

        # metadata.json is the sole commit marker.  Everything it describes is
        # descriptor-bound, fully checked, and durably present before this
        # create-only write can make the canonical directory committed.
        os.fsync(destination_fd)
        _assert_directory_entry(root_fd, sample_name, destination_identity)
        _assert_bound_directory(root_fd, output_root, root_identity)
        metadata = build_metadata(
            window,
            input_probe=input_probe,
            target_probe=target_probe,
            commit=commit,
        )
        metadata_bytes = (
            json.dumps(metadata, indent=2, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        try:
            _write_create_only_at(destination_fd, "metadata.json", metadata_bytes)
        except FileExistsError:
            # A concurrent producer may have committed first.  Accept it only
            # after the same full descriptor-bound validation.
            validate_sample_directory(
                destination,
                window,
                directory_fd=destination_fd,
                directory_entry_name=sample_name,
                **validation_arguments,
            )
            _assert_directory_entry(root_fd, sample_name, destination_identity)
            _assert_bound_directory(root_fd, output_root, root_identity)
            return "skipped", destination

        os.fsync(destination_fd)
        os.fsync(root_fd)
        validate_sample_directory(
            destination,
            window,
            directory_fd=destination_fd,
            directory_entry_name=sample_name,
            **validation_arguments,
        )
        _assert_directory_entry(root_fd, sample_name, destination_identity)
        _assert_bound_directory(root_fd, output_root, root_identity)
        return "written", destination
    finally:
        if destination_fd >= 0:
            os.close(destination_fd)
        os.close(root_fd)


def _select_candidates(
    candidates: tuple[Mapping[str, Any], ...],
    *,
    num_samples: int | None,
    ordinals: list[int] | None,
) -> list[Mapping[str, Any]]:
    if num_samples is not None and num_samples < 0:
        raise GenerationError("num_samples must be non-negative")
    if num_samples is not None and ordinals is not None:
        raise GenerationError("num_samples and ordinals are mutually exclusive")
    if ordinals is None:
        if num_samples is not None and num_samples > len(candidates):
            raise GenerationError(f"requested {num_samples} samples but only {len(candidates)} candidates exist")
        return list(candidates if num_samples is None else candidates[:num_samples])
    if len(set(ordinals)) != len(ordinals) or any(value < 0 for value in ordinals):
        raise GenerationError("ordinals must be unique non-negative integers")
    by_ordinal = {int(candidate["ordinal"]): candidate for candidate in candidates}
    missing = sorted(set(ordinals) - set(by_ordinal))
    if missing:
        raise GenerationError(f"unknown candidate ordinals: {missing}")
    return [by_ordinal[ordinal] for ordinal in ordinals]


def generate_from_manifest_publication(
    manifest_path: Path,
    audit_path: Path,
    dataset_root: Path,
    output_root: Path,
    *,
    commit: str,
    num_samples: int | None = None,
    ordinals: list[int] | None = None,
) -> dict[str, Any]:
    """Generate synchronized identity-only windows after exact source checks."""

    publication = verify_manifest_publication(manifest_path, audit_path)
    # Re-hash and decode the complete extracted source before creating the
    # output root.  The committed trust root seals every label/JPEG member, and
    # the marker-bound manifest must be an exact reconstruction of that Raw.
    fresh_candidates, fresh_audit = scan_dataset(
        dataset_root, check_images=True,
        stride_frames=publication.audit.get("window_stride_frames", WINDOW_FRAMES),
    )
    if fresh_candidates != _plain_json(publication.candidates):
        raise GenerationError(
            "current extracted Raw does not reproduce the trusted candidate manifest"
        )
    published_audit = _plain_json(publication.audit)
    if any(published_audit.get(key) != value for key, value in fresh_audit.items()):
        raise GenerationError(
            "current extracted Raw does not reproduce the sealed source audit"
        )
    members = published_audit.get("sealed_member_inventory")
    if not isinstance(members, list):
        raise GenerationError("SYNCHRONIZED_INPUT_REQUIRES_VERIFIED_MEMBER_INVENTORY")
    expected_members = {m["path"]: m for m in members}
    if len(expected_members) != len(members):
        raise GenerationError("DUPLICATE_VERIFIED_RAW_MEMBER")
    def load_formal(candidate):
        window = load_candidate_window(dataset_root, candidate, full_context=False, expected_members=expected_members)
        if window.input_frame_bytes or len(window.frame_bytes) != WINDOW_FRAMES:
            raise GenerationError("SYNCHRONIZED_SIX_SECOND_INPUT_REQUIRED")
        if not any(window.public_frames):
            raise GenerationError("EMPTY_TARGET_WINDOW")
        if any(p['jersey'] is not None or p['jersey_box_xyxy'] is not None for frame in window.public_frames for p in frame):
            raise GenerationError("JERSEY_OUTPUT_FORBIDDEN")
        prompt_for(window)  # fail before any output for an unbound kit or goalkeeper
        return window
    selected = _select_candidates(
        publication.candidates,
        num_samples=num_samples,
        ordinals=ordinals,
    )
    # Check every selected window before the first output is created. Re-load
    # for writing to avoid holding many decoded source windows in memory.
    for candidate in selected:
        load_formal(candidate)
    written = 0
    skipped = 0
    sample_ids: list[str] = []
    for candidate in selected:
        window = load_formal(candidate)
        status, destination = write_sample(window, output_root, commit=commit)
        written += int(status == "written")
        skipped += int(status == "skipped")
        sample_ids.append(destination.name)
    return {
        "task": dict(TASK),
        "candidate_count": len(selected),
        "written": written,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": sample_ids,
        "manifest_sha256": hashlib.sha256(publication.manifest_bytes).hexdigest(),
    }
