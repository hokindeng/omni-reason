"""Gate B engineering primitives for Task 431.

This module intentionally separates trusted-source intake from deterministic
materialization.  The functions here can be tested with synthetic arrays, but
they never invent EGTEA candidates or annotations.  Formal source selection
continues to be controlled by :mod:`src.pipeline.task_contract` and its
committed census trust root.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import io
import json
import math
import os
import secrets
import shutil
import stat
import subprocess
import tempfile
import zipfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from core.base import FULL_COMMIT, compute_sample_fingerprint, validate_metadata

from . import config
from .source import (
    _assert_snapshot_path,
    _capture_immutable_file,
    _fd_sha256,
    _parse_data_row,
    _stat_identity,
    is_valid_gaze_observation,
)
from .stable_fs import open_stable_directory
from .task_contract import load_trusted_generation_candidates


REQUIRED_SAMPLE_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
SOURCE_PROVENANCE_FIELDS = {
    "source_identity_sha256",
    "gaze_archive_sha256",
    "video_links_content_sha256",
    "video_links_uri_inventory_sha256",
    "video_inventory_document_sha256",
    "video_inventory_rows_sha256",
    "source_video_sha256",
    "source_url_sha256",
}
PROMPT_BYTES = (config.PROMPT.rstrip() + "\n").encode("utf-8")
TASK_ROOT = Path(__file__).resolve().parents[2]
FORMAL_CRITICAL_FILES = (
    "core/__init__.py",
    "core/base.py",
    "manifests/source_contract_v2.json",
    "requirements.txt",
    "scripts/generate.py",
    "src/pipeline/__init__.py",
    "src/pipeline/config.py",
    "src/pipeline/generation.py",
    "src/pipeline/source.py",
    "src/pipeline/stable_fs.py",
    "src/pipeline/task_contract.py",
)


class GenerationError(RuntimeError):
    """A requested Task 431 sample cannot be materialized safely."""


def _git_text(repository_root: Path, *arguments: str) -> str:
    completed = subprocess.run(
        ["git", "-C", str(repository_root), *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if completed.returncode != 0:
        raise GenerationError(completed.stderr.strip() or "git command failed")
    return completed.stdout


def resolve_formal_generation_context(
    task_root: Path = TASK_ROOT,
) -> tuple[str, bytes]:
    """Bind formal generation to HEAD bytes, not only a porcelain status sample."""

    task_root = Path(task_root).resolve(strict=True)
    repository_root = Path(
        _git_text(task_root, "rev-parse", "--show-toplevel").strip()
    ).resolve(strict=True)
    commit = _git_text(repository_root, "rev-parse", "HEAD").strip()
    if FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("git HEAD is not a full lowercase commit SHA")
    status = _git_text(
        repository_root,
        "status",
        "--porcelain=v1",
        "--untracked-files=all",
    )
    if status:
        raise GenerationError("formal generation requires a clean worktree")
    try:
        task_relative = task_root.relative_to(repository_root)
    except ValueError as error:
        raise GenerationError("Task root is outside the producing repository") from error
    repository_paths = [str(task_relative / name) for name in FORMAL_CRITICAL_FILES]
    tracked = _git_text(repository_root, "ls-files", "-v", "--", *repository_paths)
    tracked_rows = {
        line[2:]: line[0]
        for line in tracked.splitlines()
        if len(line) >= 3 and line[1] == " "
    }
    if set(tracked_rows) != set(repository_paths) or any(
        marker != "H" for marker in tracked_rows.values()
    ):
        raise GenerationError(
            "formal generation requires ordinary tracked critical files"
        )
    contract_bytes: bytes | None = None
    for relative_name, repository_name in zip(FORMAL_CRITICAL_FILES, repository_paths):
        completed = subprocess.run(
            ["git", "-C", str(repository_root), "show", f"{commit}:{repository_name}"],
            capture_output=True,
            check=False,
        )
        if completed.returncode != 0:
            raise GenerationError(f"cannot read critical file from HEAD: {relative_name}")
        try:
            worktree_bytes = (task_root / relative_name).read_bytes()
        except OSError as error:
            raise GenerationError(f"cannot read critical worktree file: {relative_name}") from error
        if worktree_bytes != completed.stdout:
            raise GenerationError(
                f"critical worktree file differs from HEAD: {relative_name}"
            )
        if relative_name == "manifests/source_contract_v2.json":
            contract_bytes = completed.stdout
    if contract_bytes is None:
        raise GenerationError("HEAD source contract was not captured")
    return commit, contract_bytes


@dataclass(frozen=True)
class GazeObservation:
    """One publisher observation in its original source order."""

    frame_index: int
    x: float
    y: float
    state: str


@dataclass(frozen=True)
class FrameGaze:
    """The deterministic gaze label for one output frame."""

    relative_frame_index: int
    source_frame_index: int
    x: int | None
    y: int | None
    state: str | None

    @property
    def valid(self) -> bool:
        return self.x is not None and self.y is not None and self.state is not None


@dataclass(frozen=True)
class VideoProbe:
    width: int
    height: int
    fps: Fraction
    num_frames: int
    codec_name: str
    pixel_format: str

    def metadata(self, role: str) -> dict[str, int | float | str]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": float(self.fps),
            "num_frames": self.num_frames,
        }


@dataclass
class _BoundOutputRoot:
    """One output directory inode held for the complete publication transaction."""

    requested_path: Path
    canonical_path: Path
    descriptor: int
    identity: tuple[int, int, int]

    def assert_path_identity(self) -> None:
        try:
            held = os.fstat(self.descriptor)
            requested = self.requested_path.lstat()
            canonical = self.canonical_path.lstat()
        except OSError as error:
            raise GenerationError("output root changed during publication") from error
        for observed in (held, requested, canonical):
            if (
                not stat.S_ISDIR(observed.st_mode)
                or stat.S_ISLNK(observed.st_mode)
                or _directory_identity(observed) != self.identity
            ):
                raise GenerationError("output root changed during publication")

    def close(self) -> None:
        if self.descriptor >= 0:
            os.close(self.descriptor)
            self.descriptor = -1

    def __enter__(self) -> "_BoundOutputRoot":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()


def parse_begaze_text(
    content: bytes,
    *,
    expected_format: str | None = None,
) -> tuple[GazeObservation, ...]:
    """Parse one already-authorized BeGaze member without changing its order.

    Source-archive identity and ZIP-member selection belong to the future Raw
    adapter.  This byte parser is the deterministic bridge from an exact
    selected member to the renderer.
    """

    try:
        lines = content.decode("utf-8-sig", errors="strict").splitlines()
    except UnicodeDecodeError as error:
        raise GenerationError("BeGaze member is not strict UTF-8 text") from error
    observations: list[GazeObservation] = []
    formats: set[str] = set()
    in_data = False
    for line_number, line in enumerate(lines, start=1):
        if not in_data:
            if line.startswith("Time\t"):
                in_data = True
            continue
        if not line.strip():
            continue
        try:
            version, frame, x, y, state = _parse_data_row(line.split())
        except (TypeError, ValueError) as error:
            raise GenerationError(
                f"BeGaze member line {line_number} is malformed: {error}"
            ) from error
        if frame < 0:
            raise GenerationError(f"BeGaze member line {line_number} has negative frame")
        formats.add(version)
        observations.append(GazeObservation(frame, x, y, state))
    if not in_data or not observations:
        raise GenerationError("BeGaze member has no data rows")
    if len(formats) != 1:
        raise GenerationError("BeGaze member mixes incompatible formats")
    observed_format = next(iter(formats))
    if expected_format is not None and observed_format != expected_format:
        raise GenerationError(
            f"BeGaze format mismatch: {observed_format} != {expected_format}"
        )
    return tuple(observations)


def _require_int(value: Any, field: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise GenerationError(f"{field} must be an integer >= {minimum}")
    return value


def _require_sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise GenerationError(f"{field} must be a lowercase SHA-256")
    return value


def validate_generation_candidate(candidate: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the exact source-complete census row used by materialization."""

    row = dict(candidate)
    expected_fields = {
        "ordinal",
        "sample_id",
        "source_id",
        "session_id",
        "window_start_frame",
        "window_end_frame_exclusive",
        "valid_gaze_frames",
        "begaze_format",
        "source_provenance",
    }
    if set(row) != expected_fields:
        raise GenerationError("candidate has missing or forbidden fields")
    ordinal = _require_int(row["ordinal"], "candidate.ordinal")
    start = _require_int(row["window_start_frame"], "candidate.window_start_frame")
    end = _require_int(
        row["window_end_frame_exclusive"],
        "candidate.window_end_frame_exclusive",
        minimum=1,
    )
    valid = _require_int(row["valid_gaze_frames"], "candidate.valid_gaze_frames")
    session_id = row["session_id"]
    if (
        not isinstance(session_id, str)
        or not session_id
        or session_id in {".", ".."}
        or "/" in session_id
        or "\\" in session_id
        or "\x00" in session_id
    ):
        raise GenerationError("candidate.session_id is unsafe")
    if start % config.WINDOW_STRIDE or end != start + config.WINDOW_FRAMES:
        raise GenerationError("candidate window violates the frozen 81-frame stride")
    if not config.MINIMUM_VALID_GAZE_FRAMES <= valid <= config.WINDOW_FRAMES:
        raise GenerationError("candidate valid-gaze count violates the quality floor")
    expected_sample_id = f"{config.TASK_SLUG}_{ordinal:09d}"
    if row["sample_id"] != expected_sample_id:
        raise GenerationError("candidate sample_id does not match its ordinal")
    if row["source_id"] != f"{session_id}:{start}:{end}":
        raise GenerationError("candidate source_id does not match its window")
    if row["begaze_format"] not in {"BeGaze-3.1", "BeGaze-3.4"}:
        raise GenerationError("candidate has an unsupported BeGaze format")
    provenance = row["source_provenance"]
    if not isinstance(provenance, dict) or set(provenance) != SOURCE_PROVENANCE_FIELDS:
        raise GenerationError("candidate source_provenance schema mismatch")
    for key in sorted(SOURCE_PROVENANCE_FIELDS):
        _require_sha256(provenance[key], f"candidate.source_provenance.{key}")
    return row


def _normalized_state(value: str) -> str:
    normalized = value.strip().casefold()
    if normalized == "fixation":
        return "fixation"
    if normalized == "saccade":
        return "saccade"
    return "unknown"


def aggregate_gaze_window(
    observations: Iterable[GazeObservation],
    *,
    window_start_frame: int,
    num_frames: int = config.WINDOW_FRAMES,
    output_width: int = config.SOURCE_VIDEO_WIDTH,
    output_height: int = config.SOURCE_VIDEO_HEIGHT,
) -> tuple[FrameGaze, ...]:
    """Aggregate publisher rows into one point/state label per video frame.

    Invalid observations do not participate in either the coordinate mean or
    state choice.  The state is taken from the final valid observation in
    source order.  Coordinates use floor scaling after averaging so every
    in-plane source coordinate maps to a valid output pixel.
    """

    start = _require_int(window_start_frame, "window_start_frame")
    count = _require_int(num_frames, "num_frames", minimum=1)
    width = _require_int(output_width, "output_width", minimum=1)
    height = _require_int(output_height, "output_height", minimum=1)
    end = start + count
    grouped: list[list[tuple[float, float, str]]] = [[] for _ in range(count)]
    for index, observation in enumerate(observations):
        if not isinstance(observation, GazeObservation):
            raise GenerationError(f"observation {index} is not GazeObservation")
        frame = _require_int(observation.frame_index, f"observation[{index}].frame_index")
        if not isinstance(observation.state, str):
            raise GenerationError(f"observation[{index}].state must be text")
        if frame < start or frame >= end:
            continue
        if isinstance(observation.x, bool) or isinstance(observation.y, bool):
            raise GenerationError(f"observation[{index}] coordinates must be numeric")
        try:
            x = float(observation.x)
            y = float(observation.y)
        except (TypeError, ValueError) as error:
            raise GenerationError(
                f"observation[{index}] coordinates must be numeric"
            ) from error
        if is_valid_gaze_observation(x, y, observation.state):
            grouped[frame - start].append((x, y, observation.state))

    labels: list[FrameGaze] = []
    for relative_index, rows in enumerate(grouped):
        source_index = start + relative_index
        if not rows:
            labels.append(
                FrameGaze(relative_index, source_index, None, None, None)
            )
            continue
        mean_x = sum(row[0] for row in rows) / len(rows)
        mean_y = sum(row[1] for row in rows) / len(rows)
        x_pixel = min(
            width - 1,
            int(math.floor(mean_x * width / config.SOURCE_GAZE_WIDTH)),
        )
        y_pixel = min(
            height - 1,
            int(math.floor(mean_y * height / config.SOURCE_GAZE_HEIGHT)),
        )
        labels.append(
            FrameGaze(
                relative_index,
                source_index,
                x_pixel,
                y_pixel,
                _normalized_state(rows[-1][2]),
            )
        )
    return tuple(labels)


def _blend_disk(
    frame: np.ndarray,
    *,
    x: int,
    y: int,
    radius: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    height, width = frame.shape[:2]
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    region = frame[y0:y1, x0:x1]
    existing = region[mask].astype(np.float64)
    overlay = np.asarray(color, dtype=np.float64)
    region[mask] = np.rint(existing * (1.0 - alpha) + overlay * alpha).astype(
        np.uint8
    )


def _blend_segment(
    frame: np.ndarray,
    *,
    start: tuple[int, int],
    end: tuple[int, int],
    radius: int,
    color: tuple[int, int, int],
    alpha: float,
) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    steps = max(abs(dx), abs(dy))
    if steps == 0:
        _blend_disk(
            frame,
            x=end[0],
            y=end[1],
            radius=radius,
            color=color,
            alpha=alpha,
        )
        return
    xs = np.rint(np.linspace(start[0], end[0], steps + 1)).astype(np.int32)
    ys = np.rint(np.linspace(start[1], end[1], steps + 1)).astype(np.int32)
    for x, y in zip(xs.tolist(), ys.tolist()):
        _blend_disk(
            frame,
            x=x,
            y=y,
            radius=radius,
            color=color,
            alpha=alpha,
        )


def _validate_labels(labels: Sequence[FrameGaze]) -> None:
    if not labels:
        raise GenerationError("gaze label sequence is empty")
    first_source = labels[0].source_frame_index
    for relative_index, label in enumerate(labels):
        if not isinstance(label, FrameGaze):
            raise GenerationError("gaze label sequence contains a non-FrameGaze value")
        if (
            label.relative_frame_index != relative_index
            or label.source_frame_index != first_source + relative_index
        ):
            raise GenerationError("gaze labels are not contiguous and frame aligned")
        if label.valid:
            if (
                not 0 <= int(label.x) < config.SOURCE_VIDEO_WIDTH
                or not 0 <= int(label.y) < config.SOURCE_VIDEO_HEIGHT
                or label.state not in {"fixation", "saccade", "unknown"}
            ):
                raise GenerationError("valid gaze label violates the frozen geometry/state")
        elif any(value is not None for value in (label.x, label.y, label.state)):
            raise GenerationError("invalid gaze labels must contain no partial point/state")


def render_gaze_target(
    labels: Sequence[FrameGaze], input_frames: np.ndarray | None = None,
) -> np.ndarray:
    """Draw measured gaze on RGB; no-RGB mode retains the legacy diagnostic.

    Formal sample writing always supplies source RGB. Drawing on the source
    directly preserves proper alpha compositing; never key compressed black
    target pixels back into an image.
    """

    _validate_labels(labels)
    frames = np.zeros(
        (
            len(labels),
            config.SOURCE_VIDEO_HEIGHT,
            config.SOURCE_VIDEO_WIDTH,
            3,
        ),
        dtype=np.uint8,
    )
    if input_frames is not None:
        if input_frames.shape != frames.shape or input_frames.dtype != np.uint8:
            raise GenerationError("overlay RGB must match the labels and frozen geometry")
        frames = input_frames.copy()
    for target_index, frame in enumerate(frames):
        history_start = max(0, target_index - config.TRAIL_FRAMES)
        for point_index in range(history_start, target_index):
            point = labels[point_index]
            if not point.valid:
                continue
            age = target_index - point_index
            alpha = (
                config.TRAIL_FRAMES - age + 1
            ) / config.TRAIL_ALPHA_DENOMINATOR
            color = config.GAZE_COLOR_RGB
            previous_index = point_index - 1
            if previous_index >= history_start:
                previous = labels[previous_index]
                if previous.valid:
                    _blend_segment(
                        frame,
                        start=(int(previous.x), int(previous.y)),
                        end=(int(point.x), int(point.y)),
                        radius=config.TRAIL_LINE_RADIUS_PX,
                        color=color,
                        alpha=alpha,
                    )
            _blend_disk(
                frame,
                x=int(point.x),
                y=int(point.y),
                radius=config.TRAIL_POINT_RADIUS_PX,
                color=color,
                alpha=alpha,
            )

        current = labels[target_index]
        if current.valid:
            if target_index > history_start and labels[target_index - 1].valid:
                _blend_segment(
                    frame,
                    start=(
                        int(labels[target_index - 1].x),
                        int(labels[target_index - 1].y),
                    ),
                    end=(int(current.x), int(current.y)),
                    radius=config.TRAIL_LINE_RADIUS_PX,
                    color=config.GAZE_COLOR_RGB,
                    alpha=1.0,
                )
            _blend_disk(
                frame,
                x=int(current.x),
                y=int(current.y),
                radius=config.CURRENT_POINT_RADIUS_PX,
                color=config.GAZE_COLOR_RGB,
                alpha=1.0,
            )
    return frames


def annotation_window_sha256(labels: Sequence[FrameGaze]) -> str:
    _validate_labels(labels)
    payload = [
        {
            "source_frame_index": label.source_frame_index,
            "point_xy": [label.x, label.y] if label.valid else None,
            "state": label.state if label.valid else None,
        }
        for label in labels
    ]
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _validate_rgb_frames(frames: np.ndarray, *, role: str) -> np.ndarray:
    expected_shape = (
        config.WINDOW_FRAMES,
        config.SOURCE_VIDEO_HEIGHT,
        config.SOURCE_VIDEO_WIDTH,
        3,
    )
    if not isinstance(frames, np.ndarray) or frames.shape != expected_shape:
        raise GenerationError(f"{role} frames must have shape {expected_shape}")
    if frames.dtype != np.uint8:
        raise GenerationError(f"{role} frames must be uint8 RGB")
    return np.ascontiguousarray(frames)


def _binary(name: str) -> str:
    path = shutil.which(name)
    if path is None:
        raise GenerationError(f"{name} is required on PATH")
    return path


def encode_h264_video(
    frames: np.ndarray,
    output_path: Path,
    *,
    pass_fds: tuple[int, ...] = (),
) -> None:
    """Encode one frozen-shape RGB stack as H.264/yuv420p MP4."""

    frames = _validate_rgb_frames(frames, role=output_path.stem)
    if os.path.lexists(output_path):
        raise GenerationError(f"refusing to overwrite video output: {output_path}")
    temporary = output_path.with_name(
        f".{output_path.name}.encoding-{secrets.token_hex(12)}.tmp.mp4"
    )
    if os.path.lexists(temporary):
        raise GenerationError(f"stale video staging path exists: {temporary}")
    command = [
        _binary("ffmpeg"),
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-video_size",
        f"{config.SOURCE_VIDEO_WIDTH}x{config.SOURCE_VIDEO_HEIGHT}",
        "-framerate",
        str(config.SOURCE_VIDEO_FPS),
        "-i",
        "pipe:0",
        "-frames:v",
        str(config.WINDOW_FRAMES),
        "-an",
        "-c:v",
        config.VIDEO_ENCODER,
        "-preset",
        config.VIDEO_PRESET,
        "-crf",
        str(config.VIDEO_CRF),
        "-pix_fmt",
        config.VIDEO_PIXEL_FORMAT,
        "-threads",
        str(config.VIDEO_THREADS),
        # -vsync cfr supports the worker's FFmpeg 4.4 and newer FFmpeg.
        # Raw input is already timestamped at exactly SOURCE_VIDEO_FPS.
        "-vsync",
        "cfr",
        "-map_metadata",
        "-1",
        "-movflags",
        "+faststart",
        str(temporary),
    ]
    try:
        completed = subprocess.run(
            command,
            input=frames.tobytes(),
            capture_output=True,
            check=False,
            pass_fds=pass_fds,
        )
        if completed.returncode != 0 or completed.stderr.strip():
            detail = completed.stderr.decode("utf-8", errors="replace").strip()
            raise GenerationError(detail or "ffmpeg encoding failed")
        if not temporary.is_file() or temporary.stat().st_size <= 0:
            raise GenerationError("ffmpeg produced no non-empty video")
        flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(
            os, "O_CLOEXEC", 0
        )
        descriptor = os.open(temporary, flags)
        try:
            value = os.fstat(descriptor)
            if not stat.S_ISREG(value.st_mode) or value.st_size <= 0:
                raise GenerationError("ffmpeg output is not a non-empty regular file")
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
        _atomic_rename_noreplace(temporary, output_path)
    except BaseException:
        # The caller's held sample directory is deliberately retained on
        # failure. Pathname cleanup could delete an entry installed after the
        # failure was detected.
        raise


def _parse_rate(value: Any, field: str) -> Fraction:
    if not isinstance(value, str):
        raise GenerationError(f"ffprobe omitted {field}")
    try:
        rate = Fraction(value)
    except (ValueError, ZeroDivisionError) as error:
        raise GenerationError(f"ffprobe returned invalid {field}") from error
    if rate <= 0:
        raise GenerationError(f"ffprobe returned non-positive {field}")
    return rate


def probe_video(path: Path, *, pass_fds: tuple[int, ...] = ()) -> VideoProbe:
    completed = subprocess.run(
        [
            _binary("ffprobe"),
            "-v",
            "error",
            "-count_frames",
            "-show_entries",
            (
                "stream=codec_type,codec_name,pix_fmt,width,height,avg_frame_rate,"
                "r_frame_rate,nb_frames,nb_read_frames"
            ),
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
        pass_fds=pass_fds,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        raise GenerationError(completed.stderr.strip() or f"ffprobe failed for {path}")
    try:
        streams = json.loads(completed.stdout).get("streams", [])
    except (AttributeError, json.JSONDecodeError) as error:
        raise GenerationError(f"ffprobe returned invalid JSON for {path}") from error
    video_streams = [
        stream for stream in streams if stream.get("codec_type") == "video"
    ]
    if len(video_streams) != 1 or len(streams) != 1:
        raise GenerationError(f"{path} must contain one video stream and no other streams")
    stream = video_streams[0]
    avg_rate = _parse_rate(stream.get("avg_frame_rate"), "avg_frame_rate")
    real_rate = _parse_rate(stream.get("r_frame_rate"), "r_frame_rate")
    if avg_rate != real_rate:
        raise GenerationError(f"{path} is not constant frame rate")
    count_text = stream.get("nb_read_frames")
    if not isinstance(count_text, str) or not count_text.isdigit():
        raise GenerationError(f"ffprobe did not count decoded frames for {path}")
    decoded_count = int(count_text)
    header_count = stream.get("nb_frames")
    if isinstance(header_count, str) and header_count.isdigit():
        if int(header_count) != decoded_count:
            raise GenerationError(f"header/decoded frame count mismatch for {path}")
    try:
        width = int(stream["width"])
        height = int(stream["height"])
    except (KeyError, TypeError, ValueError) as error:
        raise GenerationError(f"ffprobe returned invalid dimensions for {path}") from error
    return VideoProbe(
        width=width,
        height=height,
        fps=avg_rate,
        num_frames=decoded_count,
        codec_name=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
    )


def _validate_probe(probe: VideoProbe, *, role: str) -> None:
    if (
        probe.width != config.SOURCE_VIDEO_WIDTH
        or probe.height != config.SOURCE_VIDEO_HEIGHT
        or probe.fps != Fraction(config.SOURCE_VIDEO_FPS, 1)
        or probe.num_frames != config.WINDOW_FRAMES
        or probe.codec_name != config.VIDEO_CODEC
        or probe.pixel_format != config.VIDEO_PIXEL_FORMAT
    ):
        raise GenerationError(f"{role} video violates the frozen media contract: {probe}")


def decode_rgb_video(
    path: Path,
    *,
    probe: VideoProbe | None = None,
    pass_fds: tuple[int, ...] = (),
) -> np.ndarray:
    observed = probe or probe_video(path, pass_fds=pass_fds)
    completed = subprocess.run(
        [
            _binary("ffmpeg"),
            "-v",
            "error",
            "-xerror",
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
        capture_output=True,
        check=False,
        pass_fds=pass_fds,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise GenerationError(detail or f"full decode failed for {path}")
    expected_bytes = (
        observed.num_frames * observed.height * observed.width * 3
    )
    if len(completed.stdout) != expected_bytes:
        raise GenerationError(f"decoded byte count mismatch for {path}")
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        observed.num_frames,
        observed.height,
        observed.width,
        3,
    )


def decode_source_video_window(
    path: Path,
    *,
    start_frame: int,
    pass_fds: tuple[int, ...] = (),
) -> np.ndarray:
    """Decode the exact 81-frame RGB Input window from a verified source MP4."""

    start = _require_int(start_frame, "start_frame")
    end = start + config.WINDOW_FRAMES
    completed = subprocess.run(
        [
            _binary("ffmpeg"),
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-vf",
            f"trim=start_frame={start}:end_frame={end},setpts=PTS-STARTPTS",
            "-frames:v",
            str(config.WINDOW_FRAMES),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ],
        capture_output=True,
        check=False,
        pass_fds=pass_fds,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        detail = completed.stderr.decode("utf-8", errors="replace").strip()
        raise GenerationError(detail or f"source window decode failed for {path}")
    expected_bytes = (
        config.WINDOW_FRAMES
        * config.SOURCE_VIDEO_HEIGHT
        * config.SOURCE_VIDEO_WIDTH
        * 3
    )
    if len(completed.stdout) != expected_bytes:
        raise GenerationError(
            f"source video does not contain complete window [{start}, {end})"
        )
    return np.frombuffer(completed.stdout, dtype=np.uint8).reshape(
        config.WINDOW_FRAMES,
        config.SOURCE_VIDEO_HEIGHT,
        config.SOURCE_VIDEO_WIDTH,
        3,
    ).copy()


def _load_selected_gaze_sessions(
    gaze_archive: Path,
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, tuple[GazeObservation, ...]]:
    """Bind selected BeGaze members to the trusted archive digest."""

    rows = [validate_generation_candidate(candidate) for candidate in candidates]
    expected_hashes = {
        row["source_provenance"]["gaze_archive_sha256"] for row in rows
    }
    if len(expected_hashes) != 1:
        raise GenerationError("selected candidates disagree on gaze archive identity")
    snapshot = _capture_immutable_file(Path(gaze_archive), "gaze archive")
    if snapshot.sha256 != next(iter(expected_hashes)):
        raise GenerationError("materialized gaze archive does not match trusted census")
    expected_formats: dict[str, str] = {}
    for row in rows:
        existing = expected_formats.setdefault(row["session_id"], row["begaze_format"])
        if existing != row["begaze_format"]:
            raise GenerationError("one session has conflicting BeGaze formats")
    result: dict[str, tuple[GazeObservation, ...]] = {}
    try:
        with zipfile.ZipFile(io.BytesIO(snapshot.content)) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise GenerationError(f"gaze archive CRC failure: {bad_member}")
            members: dict[str, str] = {}
            for name in archive.namelist():
                if not name.startswith("gaze_data/gaze_data/") or not name.endswith(
                    ".txt"
                ):
                    continue
                session_id = Path(name).stem
                if session_id in members:
                    raise GenerationError(
                        f"gaze archive contains duplicate session: {session_id}"
                    )
                members[session_id] = name
            missing = sorted(set(expected_formats) - set(members))
            if missing:
                raise GenerationError(f"gaze archive lacks selected sessions: {missing}")
            for session_id, expected_format in sorted(expected_formats.items()):
                result[session_id] = parse_begaze_text(
                    archive.read(members[session_id]),
                    expected_format=expected_format,
                )
    except zipfile.BadZipFile as error:
        raise GenerationError("materialized gaze archive is not a valid ZIP") from error
    _assert_snapshot_path(snapshot, "gaze archive")
    return result


def _decode_verified_candidate_inputs(
    source_video_root: Path,
    candidates: Sequence[Mapping[str, Any]],
) -> dict[str, np.ndarray]:
    """Decode selected windows while each source inode remains identity-bound."""

    rows = [validate_generation_candidate(candidate) for candidate in candidates]
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(row["session_id"], []).append(row)
    outputs: dict[str, np.ndarray] = {}
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None or not hasattr(os, "pread"):
        raise GenerationError("source materialization requires Linux O_NOFOLLOW/pread")
    flags = os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
    with open_stable_directory(Path(source_video_root), "source video root") as parent:
        for session_id, session_rows in sorted(grouped.items()):
            expected_hashes = {
                row["source_provenance"]["source_video_sha256"]
                for row in session_rows
            }
            if len(expected_hashes) != 1:
                raise GenerationError(
                    f"selected candidates disagree on {session_id} video identity"
                )
            file_name = f"{session_id}.mp4"
            try:
                descriptor = os.open(file_name, flags, dir_fd=parent.descriptor)
            except OSError as error:
                raise GenerationError(
                    f"cannot open selected source video as a regular file: {file_name}"
                ) from error
            try:
                before = os.fstat(descriptor)
                if not stat.S_ISREG(before.st_mode):
                    raise GenerationError(f"selected source is not regular: {file_name}")
                identity = _stat_identity(before)
                first_hash = _fd_sha256(descriptor)
                if first_hash != next(iter(expected_hashes)):
                    raise GenerationError(
                        f"selected source video does not match trusted census: {file_name}"
                    )
                descriptor_path = Path(f"/proc/self/fd/{descriptor}")
                if not descriptor_path.exists():
                    raise GenerationError("source materialization requires Linux procfs")
                for row in sorted(
                    session_rows,
                    key=lambda item: item["window_start_frame"],
                ):
                    outputs[row["sample_id"]] = decode_source_video_window(
                        descriptor_path,
                        start_frame=row["window_start_frame"],
                        pass_fds=(descriptor,),
                    )
                second_hash = _fd_sha256(descriptor)
                after = os.fstat(descriptor)
                try:
                    current = os.stat(
                        file_name,
                        dir_fd=parent.descriptor,
                        follow_symlinks=False,
                    )
                except OSError as error:
                    raise GenerationError(
                        f"selected source changed during decode: {file_name}"
                    ) from error
                if (
                    first_hash != second_hash
                    or _stat_identity(after) != identity
                    or _stat_identity(current) != identity
                ):
                    raise GenerationError(
                        f"selected source changed during decode: {file_name}"
                    )
                parent.assert_path_identity()
            finally:
                os.close(descriptor)
    return outputs


def _dilate_support(mask: np.ndarray, radius: int) -> np.ndarray:
    expanded = mask.copy()
    for _ in range(radius):
        prior = expanded.copy()
        expanded[:, 1:, :] |= prior[:, :-1, :]
        expanded[:, :-1, :] |= prior[:, 1:, :]
        expanded[:, :, 1:] |= prior[:, :, :-1]
        expanded[:, :, :-1] |= prior[:, :, 1:]
    return expanded


def _validate_input_frame_alignment(
    decoded: np.ndarray,
    expected: np.ndarray,
) -> dict[str, float | int]:
    """Reject frame substitutions that a whole-frame MAE can hide.

    Natural adjacent frames can be very similar, so exact byte equality after
    lossy H.264 is not useful.  Instead, compare every decoded frame with the
    expected frame at every source position on a fixed spatial grid.  A frame
    is rejected only when a *different* position is measurably closer than its
    declared position.  Identical/static frames therefore remain valid while a
    shifted or swapped frame cannot borrow the generous codec MAE tolerance.
    """

    stride = config.INPUT_ALIGNMENT_SAMPLE_STRIDE
    decoded_grid = decoded[:, ::stride, ::stride, :].astype(np.int16)
    expected_grid = expected[:, ::stride, ::stride, :].astype(np.int16)
    maximum_advantage = 0.0
    maximum_index = -1
    closest_index = -1
    for frame_index in range(decoded_grid.shape[0]):
        candidate_mae = np.mean(
            np.abs(expected_grid - decoded_grid[frame_index]),
            axis=(1, 2, 3),
        )
        aligned_mae = float(candidate_mae[frame_index])
        candidate_mae[frame_index] = np.inf
        best_other_index = int(np.argmin(candidate_mae))
        advantage = aligned_mae - float(candidate_mae[best_other_index])
        if advantage > maximum_advantage:
            maximum_advantage = advantage
            maximum_index = frame_index
            closest_index = best_other_index
    if maximum_advantage > config.MIN_INPUT_MISALIGNMENT_ADVANTAGE:
        raise GenerationError(
            "decoded input frame-to-source alignment failed: "
            f"frame {maximum_index} is closer to expected frame {closest_index} "
            f"by {maximum_advantage:.6f} MAE"
        )
    return {
        "maximum_misaligned_frame_advantage": round(maximum_advantage, 6),
    }


def _validate_input_has_no_gaze_overlay(
    decoded: np.ndarray,
    expected: np.ndarray,
) -> dict[str, float | int]:
    """Reject localized or palette-shaped answer additions to model-visible Input."""

    error = np.abs(decoded.astype(np.int16) - expected.astype(np.int16))
    tile = config.INPUT_LOCAL_TILE_SIZE
    maximum_tile_mae = 0.0
    for y in range(0, decoded.shape[1], tile):
        for x in range(0, decoded.shape[2], tile):
            value = float(np.mean(error[:, y : y + tile, x : x + tile, :]))
            maximum_tile_mae = max(maximum_tile_mae, value)
    if maximum_tile_mae > config.MAX_INPUT_LOCAL_TILE_MAE:
        raise GenerationError(
            "decoded input contains a localized alteration: "
            f"tile MAE {maximum_tile_mae:.6f}"
        )

    maximum_forbidden_pixels = 0
    decoded_i16 = decoded.astype(np.int16)
    expected_i16 = expected.astype(np.int16)
    for color in config.INPUT_FORBIDDEN_PALETTE_RGB:
        palette = np.asarray(color, dtype=np.int16)
        decoded_distance = np.max(np.abs(decoded_i16 - palette), axis=3)
        source_distance = np.mean(np.abs(expected_i16 - palette), axis=3)
        forbidden = (
            (decoded_distance <= config.INPUT_FORBIDDEN_COLOR_TOLERANCE)
            & (source_distance >= config.INPUT_FORBIDDEN_SOURCE_DISTANCE)
            & (np.mean(error, axis=3) >= config.INPUT_FORBIDDEN_CHANGE_MAE)
        )
        for frame in forbidden:
            for y in range(0, frame.shape[0], tile):
                for x in range(0, frame.shape[1], tile):
                    local_y, local_x = np.nonzero(frame[y : y + tile, x : x + tile])
                    count = int(local_y.size)
                    if (
                        count >= config.MIN_INPUT_FORBIDDEN_COLOR_PIXELS
                        and int(np.ptp(local_x)) + 1
                        >= config.MIN_INPUT_FORBIDDEN_COLOR_SPAN
                        and int(np.ptp(local_y)) + 1
                        >= config.MIN_INPUT_FORBIDDEN_COLOR_SPAN
                    ):
                        maximum_forbidden_pixels = max(maximum_forbidden_pixels, count)
    if maximum_forbidden_pixels >= config.MIN_INPUT_FORBIDDEN_COLOR_PIXELS:
        raise GenerationError(
            "decoded input contains a forbidden gaze-palette structure: "
            f"{maximum_forbidden_pixels} pixels in one frame"
        )
    return {
        "maximum_local_tile_mae": round(maximum_tile_mae, 6),
        "maximum_forbidden_palette_pixels": maximum_forbidden_pixels,
    }


def _target_current_support(expected: np.ndarray) -> np.ndarray:
    color = np.asarray(config.GAZE_COLOR_RGB, dtype=np.uint8)
    return np.all(expected == color, axis=3)


def _disk_coordinates(
    x: int,
    y: int,
    radius: int,
    *,
    width: int,
    height: int,
) -> tuple[np.ndarray, np.ndarray]:
    y0, y1 = max(0, y - radius), min(height, y + radius + 1)
    x0, x1 = max(0, x - radius), min(width, x + radius + 1)
    yy, xx = np.ogrid[y0:y1, x0:x1]
    mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius * radius
    local_y, local_x = np.nonzero(mask)
    return local_y + y0, local_x + x0


def _validate_target_current_points(
    decoded: np.ndarray,
    labels: Sequence[FrameGaze],
    expected: np.ndarray,
    *,
    localization_template: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Verify color and locate the complete point/trail luminance template.

    A constant-color disk fit is biased by 4:2:0 chroma subsampling and a
    nearby fading trail. The known raster template includes the disk boundary,
    background and trail; comparing its luminance keeps one-pixel displacement
    observable without treating a codec's chroma interpolation as displacement.
    """

    _validate_labels(labels)
    if len(labels) != decoded.shape[0]:
        raise GenerationError("target labels do not match decoded frame count")
    maximum_color_mae = 0.0
    height, width = decoded.shape[1:3]
    decoded_i16 = decoded.astype(np.int16)
    for frame_index, label in enumerate(labels):
        if not label.valid:
            continue
        x, y = int(label.x), int(label.y)
        raw_y, raw_x = _disk_coordinates(
            x, y, config.CURRENT_POINT_RADIUS_PX, width=width, height=height
        )
        expected_color = np.asarray(config.GAZE_COLOR_RGB, dtype=np.uint8)
        if not np.all(expected[frame_index, raw_y, raw_x] == expected_color):
            raise GenerationError(
                f"raw target current point center/color disagrees with labels on frame {frame_index}"
            )
        ys, xs = _disk_coordinates(x, y, 3, width=width, height=height)
        score = float(np.mean(np.abs(
            decoded_i16[frame_index, ys, xs]
            - expected_color.astype(np.int16)
        )))
        maximum_color_mae = max(maximum_color_mae, score)
        if score > config.MAX_TARGET_EXTRACTED_COLOR_MAE:
            raise GenerationError(
                "decoded target current point is absent or not cyan: "
                f"frame {frame_index} color MAE {score:.6f}"
            )
        radius = config.CURRENT_POINT_RADIUS_PX + 3
        search = config.TARGET_CURRENT_SEARCH_RADIUS_PX
        y0, y1 = max(0, y-radius), min(height, y+radius+1)
        x0, x1 = max(0, x-radius), min(width, x+radius+1)
        template_frames = expected if localization_template is None else localization_template
        template = template_frames[frame_index, y0:y1, x0:x1].astype(np.float32)
        weights = np.asarray([0.299, 0.587, 0.114], dtype=np.float32)
        template_y = template @ weights
        padded = np.pad(decoded[frame_index], ((search, search), (search, search), (0, 0)))
        positions = []
        for dy in range(-search, search+1):
            for dx in range(-search, search+1):
                patch = padded[
                    y0+search+dy:y1+search+dy, x0+search+dx:x1+search+dx
                ].astype(np.float32)
                distance = float(np.mean(np.abs((patch @ weights)-template_y)))
                positions.append((distance, abs(dx)+abs(dy), dx, dy))
        _, _, dx, dy = min(positions)
        if dx != 0 or dy != 0:
            raise GenerationError(
                "decoded target current point center is wrong: "
                f"frame {frame_index} offset ({dx}, {dy})"
            )

    return {
        "maximum_extracted_current_color_mae": round(maximum_color_mae, 6),
    }


def _validate_target_semantics(
    decoded: np.ndarray,
    expected: np.ndarray,
    error: np.ndarray,
) -> dict[str, float | int]:
    """Validate marker, fixed cyan color, and trail presence on every frame."""

    support = np.any(expected != 0, axis=3)
    expanded = _dilate_support(support, config.TARGET_SUPPORT_MARGIN_PX)
    current_support = _target_current_support(expected)
    frame_active_mae: list[float] = []
    frame_energy_ratio: list[float] = []
    current_marker_mae: list[float] = []
    missing_frames: list[int] = []
    for frame_index in range(expected.shape[0]):
        frame_support = support[frame_index]
        if np.any(frame_support):
            active_mae = float(np.mean(error[frame_index][frame_support]))
            frame_active_mae.append(active_mae)
            if active_mae > config.MAX_TARGET_FRAME_ACTIVE_MAE:
                raise GenerationError(
                    "decoded target marker/trail frame error is too large: "
                    f"frame {frame_index} MAE {active_mae:.6f}"
                )
            expected_energy = float(
                np.sum(expected[frame_index], dtype=np.float64)
            )
            decoded_energy = float(
                np.sum(decoded[frame_index][expanded[frame_index]], dtype=np.float64)
            )
            energy_ratio = decoded_energy / expected_energy
            frame_energy_ratio.append(energy_ratio)
            if energy_ratio < config.MIN_TARGET_FRAME_ENERGY_RATIO:
                missing_frames.append(frame_index)
            elif energy_ratio > config.MAX_TARGET_FRAME_ENERGY_RATIO:
                raise GenerationError(
                    "decoded target has excess marker/trail energy: "
                    f"frame {frame_index} ratio {energy_ratio:.6f}"
                )

        frame_current = current_support[frame_index]
        if np.any(frame_current):
            marker_mae = float(np.mean(error[frame_index][frame_current]))
            current_marker_mae.append(marker_mae)
            if marker_mae > config.MAX_TARGET_CURRENT_MARKER_MAE:
                raise GenerationError(
                    "decoded target current marker/color is wrong or absent: "
                    f"frame {frame_index} MAE {marker_mae:.6f}"
                )

    if missing_frames:
        runs: list[tuple[int, int]] = []
        run_start = run_end = missing_frames[0]
        for frame_index in missing_frames[1:]:
            if frame_index == run_end + 1:
                run_end = frame_index
            else:
                runs.append((run_start, run_end))
                run_start = run_end = frame_index
        runs.append((run_start, run_end))
        rendered_runs = ", ".join(
            str(start) if start == end else f"{start}-{end}" for start, end in runs
        )
        raise GenerationError(
            "decoded target loses expected current marker/trajectory on frame(s): "
            + rendered_runs
        )

    background = decoded[~expanded]
    background_error = int(np.max(background)) if background.size else 0
    if background_error > config.MAX_TARGET_BACKGROUND_ERROR:
        raise GenerationError(
            "decoded target contains energy outside the expected trail support"
        )
    return {
        "maximum_frame_active_mae": round(max(frame_active_mae, default=0.0), 6),
        "minimum_frame_energy_ratio": round(min(frame_energy_ratio, default=1.0), 6),
        "maximum_frame_energy_ratio": round(max(frame_energy_ratio, default=1.0), 6),
        "maximum_current_marker_mae": round(max(current_marker_mae, default=0.0), 6),
        "maximum_background_error": background_error,
    }


def validate_decoded_frames(
    decoded: np.ndarray,
    expected: np.ndarray,
    *,
    role: str,
    labels: Sequence[FrameGaze] | None = None,
    source_frames: np.ndarray | None = None,
) -> dict[str, float | int]:
    expected = _validate_rgb_frames(expected, role=f"expected {role}")
    if decoded.shape != expected.shape or decoded.dtype != np.uint8:
        raise GenerationError(f"decoded {role} frame tensor violates the frozen shape")
    error = np.abs(decoded.astype(np.int16) - expected.astype(np.int16))
    frame_mae = np.mean(error, axis=(1, 2, 3))
    maximum_frame_mae = float(np.max(frame_mae))
    if maximum_frame_mae > config.MAX_DECODED_FRAME_MAE:
        raise GenerationError(
            f"decoded {role} exceeds frame MAE tolerance: {maximum_frame_mae:.6f}"
        )
    metrics: dict[str, float | int] = {
        "maximum_frame_mae": round(maximum_frame_mae, 6),
        "decoded_frames": int(decoded.shape[0]),
    }
    if role == "input":
        metrics.update(_validate_input_frame_alignment(decoded, expected))
        metrics.update(_validate_input_has_no_gaze_overlay(decoded, expected))
    elif role == "target" and source_frames is not None:
        if labels is None:
            raise GenerationError("overlay target validation requires frame labels")
        source_frames = _validate_rgb_frames(source_frames, role="overlay source")
        oracle = render_gaze_target(labels, source_frames)
        if not np.array_equal(expected, oracle):
            raise GenerationError("overlay target is not the source RGB plus measured gaze")
        metrics.update(_validate_input_frame_alignment(decoded, expected))
        # Colored RGB context alters 4:2:0 marker-edge luminance, even at CRF0.
        # Obtain the position template by independently encoding the RAW oracle
        # (source + labels), never by taking a template from the tested output.
        # Raw marker/label equality and decoded cyan checks remain mandatory.
        with tempfile.TemporaryDirectory(prefix="task431-overlay-oracle-") as temporary:
            reference_path = Path(temporary) / "oracle.mp4"
            encode_h264_video(oracle, reference_path)
            codec_reference = decode_rgb_video(reference_path)
        metrics.update(_validate_target_current_points(
            decoded, labels, expected, localization_template=codec_reference))
        # Test all marker/trail pixels, not a whole-frame average diluted by RGB.
        support = np.any(render_gaze_target(labels) != 0, axis=3)
        max_active = 0.0
        for frame_index in range(len(labels)):
            if support[frame_index].any():
                value = float(error[frame_index][support[frame_index]].mean())
                max_active = max(max_active, value)
                if value > config.MAX_TARGET_FRAME_ACTIVE_MAE:
                    raise GenerationError("overlay marker/trail codec error is too large")
        # Evaluate unchanged scene outside the drawing's codec margin. Saturated
        # marker edges require the separate marker tolerance above, not the
        # natural-RGB tile tolerance (4:2:0 mixes their chroma).
        background = ~_dilate_support(support, config.TARGET_SUPPORT_MARGIN_PX)
        max_tile = 0.0
        for y in range(0, decoded.shape[1], 32):
            for x in range(0, decoded.shape[2], 32):
                mask = background[:, y:y+32, x:x+32]
                count = mask.sum(axis=(1, 2)) * 3
                total = (error[:, y:y+32, x:x+32] * mask[..., None]).sum(axis=(1, 2, 3))
                value = float(np.divide(total, count, out=np.zeros_like(total, dtype=float), where=count>0).max())
                max_tile = max(max_tile, value)
        if max_tile > config.MAX_OVERLAY_BACKGROUND_TILE_MAE:
            raise GenerationError("overlay unchanged-scene local reconstruction error is too large")
        metrics.update(maximum_frame_active_mae=round(max_active, 6),
                       maximum_local_tile_mae=round(max_tile, 6))
    elif role == "target":
        if labels is None:
            raise GenerationError("decoded target validation requires frame labels")
        support = np.any(expected != 0, axis=3)
        if np.any(support):
            active_mae = float(np.mean(error[support]))
            if active_mae > config.MAX_TARGET_ACTIVE_MAE:
                raise GenerationError(
                    f"decoded target marker/trail error is too large: {active_mae:.6f}"
                )
            metrics["active_support_mae"] = round(active_mae, 6)
        else:
            background_error = int(np.max(decoded)) if decoded.size else 0
            if background_error > config.MAX_TARGET_BACKGROUND_ERROR:
                raise GenerationError("decoded all-black target is not black")
            metrics["active_support_mae"] = 0.0
            metrics["maximum_background_error"] = background_error
        metrics.update(_validate_target_semantics(decoded, expected, error))
        metrics.update(_validate_target_current_points(decoded, labels, expected))
    return metrics


def _logical_sections(
    candidate: Mapping[str, Any],
    *,
    annotation_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    row = validate_generation_candidate(candidate)
    annotation_digest = _require_sha256(annotation_sha256, "annotation_sha256")
    source = {
        "dataset": config.DATASET_NAME,
        "split": "official",
        "sample_id": row["source_id"],
        "uri": f"{config.RAW_S3_PREFIX}videos/{row['session_id']}.mp4",
    }
    optional = {
        "session_id": row["session_id"],
        "source_window": {
            "start_frame": row["window_start_frame"],
            "end_frame_exclusive": row["window_end_frame_exclusive"],
            "valid_gaze_frames": row["valid_gaze_frames"],
            "annotation_sha256": annotation_digest,
        },
        "begaze_format": row["begaze_format"],
        "source_provenance": {
            "source_video_sha256": row["source_provenance"]["source_video_sha256"],
            "source_url_sha256": row["source_provenance"]["source_url_sha256"],
        },
    }
    task = {
        "id": config.TASK_ID,
        "name": config.TASK_NAME,
        "modality": "v2v",
    }
    return task, source, optional


def build_metadata(
    candidate: Mapping[str, Any],
    *,
    input_probe: VideoProbe,
    target_probe: VideoProbe,
    commit: str,
    annotation_sha256: str,
) -> dict[str, Any]:
    if not isinstance(commit, str) or FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("pipeline commit must be a full lowercase commit SHA")
    task, source, optional = _logical_sections(
        candidate,
        annotation_sha256=annotation_sha256,
    )
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": dict(candidate)["sample_id"],
        "task": task,
        "source": source,
        "media": {
            "input": input_probe.metadata("input"),
            "target": target_probe.metadata("target"),
        },
        "pipeline": {
            "name": config.PIPELINE_NAME,
            "version": config.PIPELINE_VERSION,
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
    return metadata


def _assert_regular_file(path: Path) -> None:
    try:
        value = path.lstat()
    except FileNotFoundError as error:
        raise GenerationError(f"missing required sample file: {path.name}") from error
    if not stat.S_ISREG(value.st_mode) or value.st_size <= 0:
        raise GenerationError(f"sample file is empty, non-regular, or a symlink: {path.name}")


def _read_bound_file(descriptor: int, name: str) -> bytes:
    before = os.fstat(descriptor)
    chunks: list[bytes] = []
    offset = 0
    while offset < before.st_size:
        chunk = os.pread(descriptor, min(1024 * 1024, before.st_size - offset), offset)
        if not chunk:
            break
        chunks.append(chunk)
        offset += len(chunk)
    content = b"".join(chunks)
    if len(content) != before.st_size or _stat_identity(os.fstat(descriptor)) != _stat_identity(before):
        raise GenerationError(f"sample file changed while reading: {name}")
    return content


def _open_bound_sample_files(
    directory_fd: int,
    names: Iterable[str] = REQUIRED_SAMPLE_FILES,
) -> dict[str, tuple[int, tuple[int, int, int, int, int, int]]]:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_CLOEXEC", 0)
    result: dict[str, tuple[int, tuple[int, int, int, int, int, int]]] = {}
    try:
        for name in sorted(names):
            try:
                descriptor = os.open(name, flags, dir_fd=directory_fd)
            except OSError as error:
                raise GenerationError(
                    f"sample file is missing, non-regular, or a symlink: {name}"
                ) from error
            value = os.fstat(descriptor)
            identity = _stat_identity(value)
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            if (
                not stat.S_ISREG(value.st_mode)
                or value.st_size <= 0
                or _stat_identity(current) != identity
            ):
                os.close(descriptor)
                raise GenerationError(
                    f"sample file is empty, non-regular, or a symlink: {name}"
                )
            result[name] = (descriptor, identity)
        return result
    except BaseException:
        for descriptor, _identity in result.values():
            os.close(descriptor)
        raise


def _assert_bound_sample_files(
    directory_fd: int,
    files: Mapping[str, tuple[int, tuple[int, int, int, int, int, int]]],
) -> None:
    for name, (descriptor, identity) in files.items():
        try:
            current = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
            held = os.fstat(descriptor)
        except OSError as error:
            raise GenerationError(f"sample file changed during validation: {name}") from error
        if _stat_identity(current) != identity or _stat_identity(held) != identity:
            raise GenerationError(f"sample file changed during validation: {name}")


def _validate_uncommitted_media(
    directory_fd: int,
    *,
    input_frames: np.ndarray,
    target_frames: np.ndarray,
    labels: Sequence[FrameGaze],
) -> tuple[VideoProbe, VideoProbe]:
    expected_names = REQUIRED_SAMPLE_FILES - {"metadata.json"}
    names = set(os.listdir(directory_fd))
    if names != expected_names:
        raise GenerationError(f"uncommitted three-file contract mismatch: {sorted(names)}")
    files = _open_bound_sample_files(directory_fd, expected_names)
    try:
        if _read_bound_file(files["prompt.txt"][0], "prompt.txt") != PROMPT_BYTES:
            raise GenerationError("prompt.txt does not match the frozen prompt bytes")
        input_fd = files["input_video.mp4"][0]
        target_fd = files["target_video.mp4"][0]
        input_path = Path(f"/proc/self/fd/{input_fd}")
        target_path = Path(f"/proc/self/fd/{target_fd}")
        input_probe = probe_video(input_path, pass_fds=(input_fd,))
        target_probe = probe_video(target_path, pass_fds=(target_fd,))
        _validate_probe(input_probe, role="input")
        _validate_probe(target_probe, role="target")
        validate_decoded_frames(
            decode_rgb_video(input_path, probe=input_probe, pass_fds=(input_fd,)),
            input_frames,
            role="input",
        )
        validate_decoded_frames(
            decode_rgb_video(target_path, probe=target_probe, pass_fds=(target_fd,)),
            target_frames,
            role="target",
            labels=labels,
            source_frames=input_frames,
        )
        _assert_bound_sample_files(directory_fd, files)
        return input_probe, target_probe
    finally:
        for descriptor, _identity in files.values():
            os.close(descriptor)


def validate_sample_directory(
    directory: Path,
    *,
    candidate: Mapping[str, Any],
    labels: Sequence[FrameGaze],
    expected_commit: str,
    expected_input_frames: np.ndarray | None = None,
    expected_target_frames: np.ndarray | None = None,
    directory_fd: int | None = None,
    directory_entry_name: str | None = None,
) -> dict[str, Any]:
    row = validate_generation_candidate(candidate)
    _validate_labels(labels)
    if len(labels) != config.WINDOW_FRAMES:
        raise GenerationError("sample label count is not 81")
    observed_name = directory_entry_name or directory.name
    if observed_name != row["sample_id"] and not observed_name.startswith(
        f".{row['sample_id']}."
    ):
        raise GenerationError("sample directory is not bound to the candidate ID")
    owned_directory_fd: int | None = None
    if directory_fd is None:
        try:
            flags = (
                os.O_RDONLY
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            owned_directory_fd = os.open(directory, flags)
            directory_fd = owned_directory_fd
            directory_stat = os.fstat(directory_fd)
        except OSError as error:
            raise GenerationError(f"sample directory does not exist: {directory}") from error
    else:
        try:
            directory_stat = os.fstat(directory_fd)
        except OSError as error:
            raise GenerationError("sample directory descriptor is not valid") from error
    if not stat.S_ISDIR(directory_stat.st_mode):
        raise GenerationError("sample destination must be a real directory, not a symlink")
    assert directory_fd is not None
    files: dict[str, tuple[int, tuple[int, int, int, int, int, int]]] = {}
    try:
        names = set(os.listdir(directory_fd))
        if names != REQUIRED_SAMPLE_FILES:
            raise GenerationError(f"four-file contract mismatch: {sorted(names)}")
        files = _open_bound_sample_files(directory_fd)
        if _read_bound_file(files["prompt.txt"][0], "prompt.txt") != PROMPT_BYTES:
            raise GenerationError("prompt.txt does not match the frozen prompt bytes")
        try:
            metadata = json.loads(
                _read_bound_file(files["metadata.json"][0], "metadata.json").decode(
                    "utf-8", errors="strict"
                )
            )
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise GenerationError("metadata.json is not valid UTF-8 JSON") from error
        validate_metadata(
            metadata,
            sample_id=row["sample_id"],
            expected_commit=expected_commit,
            require_1_2=True,
        )
        annotation_digest = annotation_window_sha256(labels)
        task, source, optional = _logical_sections(row, annotation_sha256=annotation_digest)
        if metadata["task"] != task or metadata["source"] != source:
            raise GenerationError("sample task/source identity drift")
        if metadata["optional"] != optional:
            raise GenerationError("sample optional metadata drift")
        if metadata["pipeline"] != {
            "name": config.PIPELINE_NAME,
            "version": config.PIPELINE_VERSION,
            "commit": expected_commit,
        }:
            raise GenerationError("sample pipeline provenance drift")

        media_paths = {
            role: Path(f"/proc/self/fd/{files[f'{role}_video.mp4'][0]}")
            for role in ("input", "target")
        }
        input_fd = files["input_video.mp4"][0]
        target_fd = files["target_video.mp4"][0]
        input_probe = probe_video(media_paths["input"], pass_fds=(input_fd,))
        target_probe = probe_video(media_paths["target"], pass_fds=(target_fd,))
        _validate_probe(input_probe, role="input")
        _validate_probe(target_probe, role="target")
        if metadata["media"]["input"] != input_probe.metadata("input"):
            raise GenerationError("input media metadata disagrees with decoded media")
        if metadata["media"]["target"] != target_probe.metadata("target"):
            raise GenerationError("target media metadata disagrees with decoded media")
        decoded_metrics: dict[str, Any] = {}
        if expected_input_frames is not None:
            decoded_metrics["input"] = validate_decoded_frames(
                decode_rgb_video(
                    media_paths["input"],
                    probe=input_probe,
                    pass_fds=(input_fd,),
                ),
                expected_input_frames,
                role="input",
            )
        if expected_target_frames is not None:
            if expected_input_frames is None:
                raise GenerationError("overlay Target validation also requires source RGB")
            decoded_metrics["target"] = validate_decoded_frames(
                decode_rgb_video(
                    media_paths["target"],
                    probe=target_probe,
                    pass_fds=(target_fd,),
                ),
                expected_target_frames,
                role="target",
                labels=labels,
                source_frames=expected_input_frames,
            )
        _assert_bound_sample_files(directory_fd, files)
        return {"metadata": metadata, "decoded_metrics": decoded_metrics}
    finally:
        for descriptor, _identity in files.values():
            os.close(descriptor)
        if owned_directory_fd is not None:
            os.close(owned_directory_fd)


def _atomic_rename_noreplace(
    source: str | Path,
    destination: str | Path,
    *,
    source_dir_fd: int | None = None,
    destination_dir_fd: int | None = None,
) -> None:
    """Atomically rename one entry without replacing an existing destination."""

    libc = ctypes.CDLL(None, use_errno=True)
    renameat2 = getattr(libc, "renameat2", None)
    if renameat2 is None:
        raise GenerationError("atomic no-replace publication requires Linux renameat2")
    renameat2.argtypes = [
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_uint,
    ]
    renameat2.restype = ctypes.c_int
    at_fdcwd = -100
    rename_noreplace = 1
    result = renameat2(
        at_fdcwd if source_dir_fd is None else source_dir_fd,
        os.fsencode(source),
        at_fdcwd if destination_dir_fd is None else destination_dir_fd,
        os.fsencode(destination),
        rename_noreplace,
    )
    if result == 0:
        return
    error_number = ctypes.get_errno()
    if error_number in {errno.EEXIST, errno.ENOTEMPTY}:
        raise FileExistsError(f"sample destination already exists: {destination}")
    raise OSError(error_number, os.strerror(error_number), str(destination))


def _directory_identity(value: os.stat_result) -> tuple[int, int, int]:
    return value.st_dev, value.st_ino, value.st_mode


def _entry_stat(parent_descriptor: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=parent_descriptor, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _assert_directory_entry(
    parent_descriptor: int,
    name: str,
    expected_identity: tuple[int, int, int],
) -> None:
    current = _entry_stat(parent_descriptor, name)
    if (
        current is None
        or not stat.S_ISDIR(current.st_mode)
        or stat.S_ISLNK(current.st_mode)
        or _directory_identity(current) != expected_identity
    ):
        raise GenerationError(f"sample directory entry changed during publication: {name}")


def _prepare_output_root(output_root: Path) -> _BoundOutputRoot:
    requested = Path(output_root).absolute()
    requested.mkdir(parents=True, exist_ok=True)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    directory_flag = getattr(os, "O_DIRECTORY", None)
    if nofollow is None or directory_flag is None:
        raise GenerationError("atomic publication requires Linux O_NOFOLLOW/O_DIRECTORY")
    flags = os.O_RDONLY | directory_flag | nofollow | getattr(os, "O_CLOEXEC", 0)
    try:
        descriptor = os.open(requested, flags)
    except OSError as error:
        raise GenerationError(
            "output root must be a real directory, not a symlink"
        ) from error
    try:
        value = os.fstat(descriptor)
        if not stat.S_ISDIR(value.st_mode):
            raise GenerationError(
                "output root must be a real directory, not a symlink"
            )
        proc_path = Path(f"/proc/self/fd/{descriptor}")
        if not proc_path.exists():
            raise GenerationError("atomic publication requires Linux procfs")
        canonical = proc_path.resolve(strict=True)
        bound = _BoundOutputRoot(
            requested_path=requested,
            canonical_path=canonical,
            descriptor=descriptor,
            identity=_directory_identity(value),
        )
        bound.assert_path_identity()
        return bound
    except BaseException:
        os.close(descriptor)
        raise


def _open_directory_entry(
    parent_descriptor: int,
    name: str,
) -> tuple[int, tuple[int, int, int]]:
    flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        descriptor = os.open(name, flags, dir_fd=parent_descriptor)
    except OSError as error:
        raise GenerationError(
            f"sample destination must be a real directory, not a symlink: {name}"
        ) from error
    try:
        value = os.fstat(descriptor)
        identity = _directory_identity(value)
        if not stat.S_ISDIR(value.st_mode):
            raise GenerationError(f"sample destination is not a directory: {name}")
        _assert_directory_entry(parent_descriptor, name, identity)
        return descriptor, identity
    except BaseException:
        os.close(descriptor)
        raise


def _write_create_only(path: Path, content: bytes) -> None:
    flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    descriptor = os.open(path, flags, 0o644)
    try:
        offset = 0
        while offset < len(content):
            written = os.write(descriptor, content[offset:])
            if written <= 0:
                raise GenerationError(f"short write for {path.name}")
            offset += written
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _validate_existing_sample(
    root: _BoundOutputRoot,
    entry_name: str,
    *,
    candidate: Mapping[str, Any],
    labels: Sequence[FrameGaze],
    expected_commit: str,
    expected_input_frames: np.ndarray,
    expected_target_frames: np.ndarray,
) -> dict[str, Any]:
    descriptor, identity = _open_directory_entry(root.descriptor, entry_name)
    try:
        directory = Path(f"/proc/self/fd/{descriptor}")
        result = validate_sample_directory(
            directory,
            candidate=candidate,
            labels=labels,
            expected_commit=expected_commit,
            expected_input_frames=expected_input_frames,
            expected_target_frames=expected_target_frames,
            directory_fd=descriptor,
            directory_entry_name=entry_name,
        )
        _assert_directory_entry(root.descriptor, entry_name, identity)
        root.assert_path_identity()
        return result
    finally:
        os.close(descriptor)


def validate_visible_source_window(input_frames: np.ndarray) -> None:
    """Reject a blank/privacy-blacked frame before creating any sample files."""
    frames = _validate_rgb_frames(input_frames, role="input")
    blank = np.flatnonzero(
        frames.max(axis=(1, 2, 3)) < config.MINIMUM_NONBLANK_FRAME_MAX
    )
    if len(blank):
        raise GenerationError(
            "source window contains privacy-blacked or blank frames: "
            + ",".join(str(int(index)) for index in blank)
        )


def write_sample(
    candidate: Mapping[str, Any],
    input_frames: np.ndarray,
    labels: Sequence[FrameGaze],
    output_root: Path,
    *,
    commit: str,
) -> tuple[str, Path]:
    """Render, validate, and commit one canonical sample without directory rename.

    A valid same-identity destination is verified and skipped.  Any invalid or
    colliding entry aborts; ``metadata.json`` is the create-only commit marker.
    """

    row = validate_generation_candidate(candidate)
    input_frames = _validate_rgb_frames(input_frames, role="input")
    validate_visible_source_window(input_frames)
    _validate_labels(labels)
    if len(labels) != config.WINDOW_FRAMES:
        raise GenerationError("candidate needs exactly 81 frame labels")
    if labels[0].source_frame_index != row["window_start_frame"]:
        raise GenerationError("gaze labels do not start at the candidate window")
    valid_count = sum(label.valid for label in labels)
    if valid_count != row["valid_gaze_frames"]:
        raise GenerationError("render labels disagree with candidate valid-gaze count")
    target_frames = _validate_rgb_frames(render_gaze_target(labels, input_frames), role="target")
    annotation_digest = annotation_window_sha256(labels)
    with _prepare_output_root(Path(output_root)) as root:
        destination = root.canonical_path / row["sample_id"]
        if _entry_stat(root.descriptor, row["sample_id"]) is not None:
            result = _validate_existing_sample(
                root,
                row["sample_id"],
                candidate=row,
                labels=labels,
                expected_commit=commit,
                expected_input_frames=input_frames,
                expected_target_frames=target_frames,
            )
            if result["metadata"]["optional"]["source_window"][
                "annotation_sha256"
            ] != annotation_digest:
                raise GenerationError("existing sample annotation identity collision")
            return "skipped", destination

        root.assert_path_identity()
        try:
            os.mkdir(row["sample_id"], mode=0o700, dir_fd=root.descriptor)
        except FileExistsError:
            _validate_existing_sample(
                root,
                row["sample_id"],
                candidate=row,
                labels=labels,
                expected_commit=commit,
                expected_input_frames=input_frames,
                expected_target_frames=target_frames,
            )
            return "skipped", destination
        sample_fd, sample_identity = _open_directory_entry(
            root.descriptor,
            row["sample_id"],
        )
        sample_directory = Path(f"/proc/self/fd/{sample_fd}")
        try:
            inherited = (sample_fd,)
            encode_h264_video(
                input_frames,
                sample_directory / "input_video.mp4",
                pass_fds=inherited,
            )
            encode_h264_video(
                target_frames,
                sample_directory / "target_video.mp4",
                pass_fds=inherited,
            )
            _write_create_only(sample_directory / "prompt.txt", PROMPT_BYTES)
            input_probe, target_probe = _validate_uncommitted_media(
                sample_fd,
                input_frames=input_frames,
                target_frames=target_frames,
                labels=labels,
            )
            metadata = build_metadata(
                row,
                input_probe=input_probe,
                target_probe=target_probe,
                commit=commit,
                annotation_sha256=annotation_digest,
            )
            _write_create_only(
                sample_directory / "metadata.json",
                (json.dumps(metadata, indent=2, ensure_ascii=False) + "\n").encode(
                    "utf-8"
                ),
            )
            os.fsync(sample_fd)
            _assert_directory_entry(
                root.descriptor,
                row["sample_id"],
                sample_identity,
            )
            root.assert_path_identity()
            validate_sample_directory(
                sample_directory,
                candidate=row,
                labels=labels,
                expected_commit=commit,
                expected_input_frames=input_frames,
                expected_target_frames=target_frames,
                directory_fd=sample_fd,
                directory_entry_name=row["sample_id"],
            )
            _assert_directory_entry(
                root.descriptor,
                row["sample_id"],
                sample_identity,
            )
            os.fsync(root.descriptor)
            root.assert_path_identity()
            return "written", destination
        finally:
            # An interrupted directory has no Metadata commit marker or fails
            # full validation.  Never pathname-delete it; a later run reports
            # the exact incomplete destination for explicit recovery.
            os.close(sample_fd)


def prepare_labels_for_candidate(
    candidate: Mapping[str, Any],
    observations: Iterable[GazeObservation],
) -> tuple[FrameGaze, ...]:
    row = validate_generation_candidate(candidate)
    start = row["window_start_frame"]
    # Inspect every raw row, not only the last row's normalized event state:
    # a Blink followed by Fixation must not contaminate the coordinate mean.
    observations = tuple(
        p for p in observations if start <= p.frame_index < start + config.WINDOW_FRAMES
    )
    for observation in observations:
        if observation.state.strip().casefold() not in {"fixation", "saccade"}:
            raise GenerationError("gaze quality: Blink/unclassified source row")
        if not (
            math.isfinite(observation.x) and math.isfinite(observation.y)
            and 0 <= observation.x < config.SOURCE_GAZE_WIDTH
            and 0 <= observation.y < config.SOURCE_GAZE_HEIGHT
        ):
            raise GenerationError("gaze quality: invalid source coordinate")
    labels = aggregate_gaze_window(
        observations,
        window_start_frame=row["window_start_frame"],
    )
    if sum(label.valid for label in labels) != row["valid_gaze_frames"]:
        raise GenerationError("source observations disagree with the trusted census row")
    if not all(label.valid for label in labels):
        raise GenerationError("gaze quality: every production frame must be tracked")
    if any(
        math.hypot(b.x - a.x, b.y - a.y) > config.MAXIMUM_ADJACENT_GAZE_STEP_PX
        for a, b in zip(labels, labels[1:])
    ):
        raise GenerationError("gaze quality: adjacent step exceeds 80 pixel QC ceiling")
    return labels


def _generate_from_trusted_sources(
    census_path: Path,
    gaze_archive: Path,
    source_video_root: Path,
    output_root: Path,
    *,
    commit: str,
    num_samples: int | None = None,
    contract_bytes: bytes | None = None,
    ordinals: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Generate first-N samples from an independently trusted source census.

    The currently committed Task 431 source contract is BLOCKED, so production
    calls fail before reading Raw or creating ``output_root``.  This function
    becomes reachable only after reviewed Raw produces a matching committed
    census trust root.
    """

    if not isinstance(commit, str) or FULL_COMMIT.fullmatch(commit) is None:
        raise GenerationError("pipeline commit must be a full lowercase commit SHA")
    try:
        candidates = load_trusted_generation_candidates(
            census_path,
            num_samples,
            contract_bytes=contract_bytes,
            ordinals=ordinals,
        )
    except ValueError as error:
        raise GenerationError(str(error)) from error
    if not candidates:
        raise GenerationError("trusted census selected no candidates")
    observations_by_session = _load_selected_gaze_sessions(gaze_archive, candidates)
    written = 0
    skipped = 0
    sample_ids: list[str] = []
    for candidate in candidates:
        # Keep at most one source window in memory. Loading all candidate RGB
        # arrays at once would require terabytes for the complete census.
        labels = prepare_labels_for_candidate(
            candidate,
            observations_by_session[candidate["session_id"]],
        )
        input_by_sample = _decode_verified_candidate_inputs(
            source_video_root, (candidate,),
        )
        status, destination = write_sample(
            candidate,
            input_by_sample[candidate["sample_id"]],
            labels,
            output_root,
            commit=commit,
        )
        written += int(status == "written")
        skipped += int(status == "skipped")
        sample_ids.append(destination.name)
        del input_by_sample
    return {
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
        "requested_samples": len(candidates),
        "written": written,
        "skipped": skipped,
        "failed": 0,
        "sample_ids": sample_ids,
    }


def generate_from_trusted_sources_synthetic(
    census_path: Path,
    gaze_archive: Path,
    source_video_root: Path,
    output_root: Path,
    *,
    commit: str,
    num_samples: int | None = None,
    ordinals: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Explicit test-only entry point with an injected commit and contract path."""

    return _generate_from_trusted_sources(
        census_path,
        gaze_archive,
        source_video_root,
        output_root,
        commit=commit,
        num_samples=num_samples,
        ordinals=ordinals,
    )


def generate_from_trusted_sources(
    census_path: Path,
    gaze_archive: Path,
    source_video_root: Path,
    output_root: Path,
    *,
    num_samples: int | None = None,
    ordinals: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Formal entry point bound to the exact critical files stored in HEAD."""

    commit, contract_bytes = resolve_formal_generation_context()
    return _generate_from_trusted_sources(
        census_path,
        gaze_archive,
        source_video_root,
        output_root,
        commit=commit,
        num_samples=num_samples,
        contract_bytes=contract_bytes,
        ordinals=ordinals,
    )
