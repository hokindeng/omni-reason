"""Strict, dependency-free EGTEA Gaze+ source inspection."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import shutil
import stat
import subprocess
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

from . import config
from .stable_fs import open_stable_directory, reopen_stable_directory


@dataclass(frozen=True)
class SessionGazeStats:
    session_id: str
    format_version: str
    source_rows: int
    malformed_rows: int
    first_frame: int
    last_frame: int
    annotation_extent_frames: int
    frames_with_rows: int
    frames_with_valid_point: int
    duplicate_observations: int
    maximum_observations_per_frame: int
    invalid_point_rows: int
    state_rows: dict[str, int]
    valid_frame_indices: tuple[int, ...]


@dataclass(frozen=True)
class VideoInventory:
    """Validated file-bound Task 431 video inventory."""

    bytes: int
    sha256: str
    rows: dict[str, dict[str, Any]]


@dataclass(frozen=True)
class _ImmutableFileSnapshot:
    """One path-checked regular-file byte snapshot used for parsing and identity."""

    canonical_path: Path
    parent_identity: tuple[int, int, int]
    identity: tuple[int, int, int, int, int, int]
    content: bytes
    sha256: str


VIDEO_INVENTORY_SCHEMA = "task431-video-inventory/2"


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(
        value, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _fd_sha256(descriptor: int) -> str:
    """Hash one already-open inode without reopening its pathname."""

    digest = hashlib.sha256()
    offset = 0
    while True:
        chunk = os.pread(descriptor, 1024 * 1024, offset)
        if not chunk:
            return digest.hexdigest()
        digest.update(chunk)
        offset += len(chunk)


def _capture_immutable_file(path: Path, label: str) -> _ImmutableFileSnapshot:
    """Capture one regular source through one canonical ``O_NOFOLLOW`` fd."""

    path = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None or not hasattr(os, "pread"):
        raise RuntimeError(
            "Task 431 source verification requires Linux O_NOFOLLOW and pread"
        )
    flags = os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
    with open_stable_directory(path.parent, label) as parent:
        try:
            descriptor = os.open(path.name, flags, dir_fd=parent.descriptor)
        except FileNotFoundError as error:
            raise ValueError(f"{label} does not exist") from error
        except OSError as error:
            raise ValueError(f"{label} must be a regular non-symlink file") from error
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(f"{label} must be a regular non-symlink file")
            identity = _stat_identity(before)
            chunks: list[bytes] = []
            offset = 0
            while True:
                chunk = os.pread(descriptor, 1024 * 1024, offset)
                if not chunk:
                    break
                chunks.append(chunk)
                offset += len(chunk)
            content = b"".join(chunks)
            if (
                len(content) != before.st_size
                or _stat_identity(os.fstat(descriptor)) != identity
            ):
                raise ValueError(f"{label} changed while its bytes were captured")
            try:
                current_entry = os.stat(
                    path.name,
                    dir_fd=parent.descriptor,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise ValueError(
                    f"{label} changed while its bytes were captured"
                ) from error
            if _stat_identity(current_entry) != identity:
                raise ValueError(f"{label} changed while its bytes were captured")
            parent.assert_path_identity()
            return _ImmutableFileSnapshot(
                canonical_path=parent.canonical_path / path.name,
                parent_identity=parent.identity,
                identity=identity,
                content=content,
                sha256=hashlib.sha256(content).hexdigest(),
            )
        finally:
            os.close(descriptor)


def _assert_snapshot_path(snapshot: _ImmutableFileSnapshot, label: str) -> None:
    """Reject replacement between byte capture and completion of parsing."""

    try:
        with reopen_stable_directory(
            snapshot.canonical_path.parent,
            snapshot.parent_identity,
            label,
        ) as parent:
            current = os.stat(
                snapshot.canonical_path.name,
                dir_fd=parent.descriptor,
                follow_symlinks=False,
            )
            if _stat_identity(current) != snapshot.identity:
                raise ValueError(f"{label} changed while it was parsed")
            parent.assert_path_identity()
    except (OSError, ValueError) as error:
        raise ValueError(f"{label} changed while it was parsed") from error


def _text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _validate_sha256(value: Any, field: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{field} must be a lowercase hexadecimal SHA-256")
    return value


def _video_url_identity(value: Any, field: str) -> tuple[str, str]:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{field} must be a non-empty HTTPS URL")
    parsed = urlparse(value)
    if (
        parsed.scheme != "https"
        or not parsed.netloc
        or parsed.username is not None
        or parsed.password is not None
        or parsed.fragment
    ):
        raise ValueError(
            f"{field} must be a stable HTTPS URL without credentials or fragment"
        )
    name = Path(parsed.path).name
    if not name.lower().endswith(".mp4") or len(name) <= 4:
        raise ValueError(f"{field} is not an MP4 URL")
    return name[:-4], value


def _timecode_to_frame(value: str) -> int:
    parts = value.split(":")
    if len(parts) != 4:
        raise ValueError(f"invalid BeGaze frame timecode: {value!r}")
    hours, minutes, seconds, frame = (int(part) for part in parts)
    if min(hours, minutes, seconds, frame) < 0:
        raise ValueError(f"negative BeGaze frame timecode: {value!r}")
    if minutes >= 60 or seconds >= 60 or frame >= config.SOURCE_VIDEO_FPS:
        raise ValueError(f"out-of-range BeGaze frame timecode: {value!r}")
    return (
        (hours * 3600 + minutes * 60 + seconds) * config.SOURCE_VIDEO_FPS
        + frame
    )


def _parse_data_row(parts: list[str]) -> tuple[str, int, float, float, str]:
    if len(parts) == 7:
        return "BeGaze-3.1", int(parts[5]), float(parts[3]), float(parts[4]), parts[6]
    if len(parts) == 26:
        return (
            "BeGaze-3.4",
            _timecode_to_frame(parts[-2]),
            float(parts[5]),
            float(parts[6]),
            parts[-1],
        )
    raise ValueError(f"unsupported gaze row with {len(parts)} fields")


def is_valid_gaze_observation(x: float, y: float, state: str) -> bool:
    """Screen coordinates and conservative zero-valued tracking-loss records.

    Real BeGaze exports contain long all-zero runs with state '-'. These
    must not become corner fixation targets. Zero-valued Blink/unknown rows
    are likewise excluded; a classified Fixation/Saccade at the origin and
    nonzero in-bounds unknown coordinates remain eligible. No interpolation
    or blanket rejection of legitimate border coordinates is performed.
    """
    return (
        math.isfinite(x)
        and math.isfinite(y)
        and 0 <= x < config.SOURCE_GAZE_WIDTH
        and 0 <= y < config.SOURCE_GAZE_HEIGHT
        and not (
            x == 0 and y == 0
            and state.strip().casefold() not in {"fixation", "saccade"}
        )
    )


def _inspect_gaze_member(archive: zipfile.ZipFile, member: str) -> SessionGazeStats:
    session_id = Path(member).stem
    row_counts: Counter[int] = Counter()
    valid_frames: set[int] = set()
    state_rows: Counter[str] = Counter()
    formats: set[str] = set()
    source_rows = 0
    malformed_rows = 0
    invalid_point_rows = 0
    in_data = False
    first_frame: int | None = None
    last_frame: int | None = None

    with archive.open(member) as raw_file:
        for line_number, raw_line in enumerate(raw_file, start=1):
            line = raw_line.decode("utf-8-sig", errors="strict").rstrip("\r\n")
            if not in_data:
                if line.startswith("Time\t"):
                    in_data = True
                continue
            if not line.strip():
                continue
            try:
                version, frame, x, y, gaze_type = _parse_data_row(line.split())
            except (TypeError, ValueError) as error:
                malformed_rows += 1
                raise ValueError(
                    f"{member}:{line_number}: malformed gaze row: {error}"
                ) from error
            if frame < 0:
                raise ValueError(f"{member}:{line_number}: negative frame")
            formats.add(version)
            source_rows += 1
            row_counts[frame] += 1
            state_rows[gaze_type] += 1
            first_frame = frame if first_frame is None else min(first_frame, frame)
            last_frame = frame if last_frame is None else max(last_frame, frame)
            if is_valid_gaze_observation(x, y, gaze_type):
                valid_frames.add(frame)
            else:
                invalid_point_rows += 1

    if not in_data or not source_rows or first_frame is None or last_frame is None:
        raise ValueError(f"{member}: missing BeGaze data")
    if len(formats) != 1:
        raise ValueError(f"{member}: mixed BeGaze formats: {sorted(formats)}")
    return SessionGazeStats(
        session_id=session_id,
        format_version=next(iter(formats)),
        source_rows=source_rows,
        malformed_rows=malformed_rows,
        first_frame=first_frame,
        last_frame=last_frame,
        annotation_extent_frames=last_frame + 1,
        frames_with_rows=len(row_counts),
        frames_with_valid_point=len(valid_frames),
        duplicate_observations=sum(count - 1 for count in row_counts.values()),
        maximum_observations_per_frame=max(row_counts.values()),
        invalid_point_rows=invalid_point_rows,
        state_rows=dict(sorted(state_rows.items())),
        valid_frame_indices=tuple(sorted(valid_frames)),
    )


def _inspect_gaze_bytes(content: bytes) -> list[SessionGazeStats]:
    """Parse the exact bytes already sealed by ``_capture_immutable_file``."""

    try:
        with zipfile.ZipFile(io.BytesIO(content)) as archive:
            bad_member = archive.testzip()
            if bad_member is not None:
                raise ValueError(f"gaze archive CRC failure: {bad_member}")
            members = sorted(
                name
                for name in archive.namelist()
                if name.startswith("gaze_data/gaze_data/") and name.endswith(".txt")
            )
            if not members:
                raise ValueError("gaze archive contains no session text files")
            stems = [Path(member).stem for member in members]
            if len(stems) != len(set(stems)):
                raise ValueError("gaze archive has duplicate session stems")
            return [_inspect_gaze_member(archive, member) for member in members]
    except zipfile.BadZipFile as error:
        raise ValueError("invalid gaze ZIP") from error


def _inspect_gaze_snapshot(
    path: Path,
) -> tuple[list[SessionGazeStats], _ImmutableFileSnapshot]:
    snapshot = _capture_immutable_file(path, "gaze archive")
    result = _inspect_gaze_bytes(snapshot.content)
    _assert_snapshot_path(snapshot, "gaze archive")
    return result, snapshot


def inspect_gaze_archive(path: Path) -> list[SessionGazeStats]:
    result, _snapshot = _inspect_gaze_snapshot(path)
    return result


def _load_video_link_bytes(content: bytes) -> dict[str, str]:
    """Parse the exact bytes used for the video-link content identity."""

    try:
        lines = content.decode("utf-8").splitlines()
    except UnicodeDecodeError as error:
        raise ValueError("video link list is not valid UTF-8") from error
    result: dict[str, str] = {}
    for line_number, line in enumerate(lines, 1):
        value = line.strip()
        if not value:
            continue
        session_id, stable_url = _video_url_identity(
            value, f"video link line {line_number}"
        )
        if session_id in result:
            raise ValueError(f"duplicate video session: {session_id}")
        result[session_id] = stable_url
    if not result:
        raise ValueError("video link list is empty")
    return dict(sorted(result.items()))


def _load_video_link_snapshot(
    path: Path,
) -> tuple[dict[str, str], _ImmutableFileSnapshot]:
    snapshot = _capture_immutable_file(path, "video link list")
    result = _load_video_link_bytes(snapshot.content)
    _assert_snapshot_path(snapshot, "video link list")
    return result, snapshot


def load_video_links(path: Path) -> dict[str, str]:
    result, _snapshot = _load_video_link_snapshot(path)
    return result


def _probe_video(
    path: Path,
    session_id: str,
    *,
    pass_fds: tuple[int, ...] = (),
) -> dict[str, int | float]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise RuntimeError("ffprobe is required to verify the video inventory")
    command = [
        ffprobe,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=width,height,avg_frame_rate,r_frame_rate,nb_frames,nb_read_frames",
        "-of",
        "json",
        str(path),
    ]
    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
        pass_fds=pass_fds,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or "unknown ffprobe failure"
        raise ValueError(f"{session_id}: ffprobe failed: {detail}")
    if completed.stderr.strip():
        raise ValueError(
            f"{session_id}: ffprobe reported diagnostics: {completed.stderr.strip()}"
        )
    try:
        streams = json.loads(completed.stdout).get("streams", [])
    except (AttributeError, json.JSONDecodeError) as error:
        raise ValueError(f"{session_id}: ffprobe returned invalid JSON") from error
    if len(streams) != 1 or not isinstance(streams[0], dict):
        raise ValueError(f"{session_id}: expected exactly one probed video stream")
    stream = streams[0]

    def parse_rate(field: str) -> float:
        value = stream.get(field)
        if not isinstance(value, str) or "/" not in value:
            raise ValueError(f"{session_id}: ffprobe lacks {field}")
        numerator_text, denominator_text = value.split("/", 1)
        numerator = int(numerator_text)
        denominator = int(denominator_text)
        if denominator == 0:
            raise ValueError(f"{session_id}: invalid {field}")
        return numerator / denominator

    avg_fps = parse_rate("avg_frame_rate")
    real_fps = parse_rate("r_frame_rate")
    if avg_fps != float(config.SOURCE_VIDEO_FPS) or real_fps != avg_fps:
        raise ValueError(
            f"{session_id}: decoded FPS is not constant {config.SOURCE_VIDEO_FPS}"
        )
    count_text = stream.get("nb_read_frames")
    if not isinstance(count_text, str) or not count_text.isdigit() or int(count_text) <= 0:
        raise ValueError(f"{session_id}: ffprobe did not count positive video frames")
    num_frames = int(count_text)
    header_count = stream.get("nb_frames")
    if isinstance(header_count, str) and header_count.isdigit():
        if int(header_count) != num_frames:
            raise ValueError(f"{session_id}: header/decode frame-count mismatch")
    width = stream.get("width")
    height = stream.get("height")
    if isinstance(width, bool) or not isinstance(width, int):
        raise ValueError(f"{session_id}: ffprobe returned invalid width")
    if isinstance(height, bool) or not isinstance(height, int):
        raise ValueError(f"{session_id}: ffprobe returned invalid height")
    return {
        "width": width,
        "height": height,
        "fps": avg_fps,
        "num_frames": num_frames,
    }


def _decode_video(
    path: Path,
    session_id: str,
    *,
    pass_fds: tuple[int, ...] = (),
) -> None:
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required to verify the video inventory")
    completed = subprocess.run(
        [
            ffmpeg,
            "-v",
            "error",
            "-xerror",
            "-nostdin",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
        pass_fds=pass_fds,
    )
    if completed.returncode != 0 or completed.stderr.strip():
        detail = completed.stderr.strip() or "unknown full-decode failure"
        raise ValueError(f"{session_id}: full-frame decode failed: {detail}")


def _stat_identity(value: os.stat_result) -> tuple[int, int, int, int, int, int]:
    return (
        value.st_dev,
        value.st_ino,
        value.st_mode,
        value.st_size,
        value.st_mtime_ns,
        value.st_ctime_ns,
    )


def _verify_local_video(path: Path, session_id: str) -> dict[str, Any]:
    """Verify one canonical regular file through a single open descriptor."""

    path = Path(path)
    nofollow = getattr(os, "O_NOFOLLOW", None)
    if nofollow is None or not hasattr(os, "pread"):
        raise RuntimeError(
            "Task 431 media verification requires Linux O_NOFOLLOW and pread"
        )
    flags = os.O_RDONLY | nofollow | getattr(os, "O_CLOEXEC", 0)
    with open_stable_directory(path.parent, f"{session_id}: local MP4") as parent:
        try:
            descriptor = os.open(path.name, flags, dir_fd=parent.descriptor)
        except FileNotFoundError as error:
            raise ValueError(f"{session_id}: local MP4 does not exist") from error
        except OSError as error:
            raise ValueError(
                f"{session_id}: local MP4 must be a regular non-symlink file"
            ) from error
        try:
            before = os.fstat(descriptor)
            if not stat.S_ISREG(before.st_mode):
                raise ValueError(
                    f"{session_id}: local MP4 must be a regular non-symlink file"
                )
            before_identity = _stat_identity(before)
            first_sha256 = _fd_sha256(descriptor)
            if _stat_identity(os.fstat(descriptor)) != before_identity:
                raise ValueError(f"{session_id}: local MP4 changed during verification")

            descriptor_path = Path(f"/proc/self/fd/{descriptor}")
            if not descriptor_path.exists():
                raise RuntimeError("Task 431 media verification requires Linux procfs")
            inherited = (descriptor,)
            probe = _probe_video(
                descriptor_path,
                session_id,
                pass_fds=inherited,
            )
            _decode_video(
                descriptor_path,
                session_id,
                pass_fds=inherited,
            )
            second_sha256 = _fd_sha256(descriptor)
            after = os.fstat(descriptor)
            try:
                current_entry = os.stat(
                    path.name,
                    dir_fd=parent.descriptor,
                    follow_symlinks=False,
                )
            except OSError as error:
                raise ValueError(
                    f"{session_id}: local MP4 changed during verification"
                ) from error
            if (
                _stat_identity(after) != before_identity
                or second_sha256 != first_sha256
                or _stat_identity(current_entry) != before_identity
            ):
                raise ValueError(f"{session_id}: local MP4 changed during verification")
            parent.assert_path_identity()
            return {
                "bytes": before.st_size,
                "sha256": first_sha256,
                **probe,
            }
        finally:
            os.close(descriptor)


def _validate_video_inventory_rows(
    videos: Any, *, inventory_parent: Path
) -> dict[str, dict[str, Any]]:
    if not isinstance(videos, list) or not videos:
        raise ValueError("video inventory must contain a non-empty videos list")
    result: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(videos):
        if not isinstance(row, dict):
            raise ValueError(f"video inventory row {index} must be an object")
        session_id = row.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError(f"video inventory row {index} lacks session_id")
        if session_id in result:
            raise ValueError(f"duplicate video inventory session: {session_id}")
        source_session, _ = _video_url_identity(
            row.get("source_url"), f"{session_id}.source_url"
        )
        if source_session != session_id:
            raise ValueError(
                f"{session_id}: source_url stem {source_session!r} does not match session_id"
            )
        local_path_value = row.get("local_path")
        if not isinstance(local_path_value, str) or not local_path_value:
            raise ValueError(f"{session_id}: local_path must be a non-empty string")
        local_path = Path(local_path_value)
        if not local_path.is_absolute():
            local_path = inventory_parent / local_path
        verified = _verify_local_video(local_path, session_id)
        actual_bytes = verified["bytes"]
        actual_sha256 = verified["sha256"]
        probe = {
            "width": verified["width"],
            "height": verified["height"],
            "fps": verified["fps"],
            "num_frames": verified["num_frames"],
        }

        for field in ("bytes", "num_frames"):
            value = row.get(field)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{session_id}: invalid {field}")
        if row.get("width") != config.SOURCE_VIDEO_WIDTH:
            raise ValueError(
                f"{session_id}: width is not {config.SOURCE_VIDEO_WIDTH}"
            )
        if row.get("height") != config.SOURCE_VIDEO_HEIGHT:
            raise ValueError(
                f"{session_id}: height is not {config.SOURCE_VIDEO_HEIGHT}"
            )
        fps = row.get("fps")
        if (
            isinstance(fps, bool)
            or not isinstance(fps, (int, float))
            or not math.isfinite(float(fps))
            or float(fps) != float(config.SOURCE_VIDEO_FPS)
        ):
            raise ValueError(f"{session_id}: FPS is not {config.SOURCE_VIDEO_FPS}")
        declared_sha256 = _validate_sha256(row.get("sha256"), f"{session_id}.sha256")
        expected_actual = {
            "bytes": actual_bytes,
            "sha256": actual_sha256,
            **probe,
        }
        for field, actual in expected_actual.items():
            declared = row.get(field)
            if isinstance(actual, float):
                matches = (
                    not isinstance(declared, bool)
                    and isinstance(declared, (int, float))
                    and float(declared) == actual
                )
            else:
                matches = declared == actual
            if not matches:
                raise ValueError(
                    f"{session_id}: declared {field} does not match verified local MP4"
                )
        if declared_sha256 != actual_sha256:
            raise ValueError(
                f"{session_id}: declared sha256 does not match verified local MP4"
            )
        # local_path is ingestion-only. Persistent identity is invariant to local
        # file placement and contains verified media facts, never host paths.
        result[session_id] = {
            "session_id": session_id,
            "source_url": row["source_url"],
            "bytes": actual_bytes,
            "sha256": actual_sha256,
            "width": probe["width"],
            "height": probe["height"],
            "fps": probe["fps"],
            "num_frames": probe["num_frames"],
        }
    return dict(sorted(result.items()))


def load_video_inventory(path: Path) -> VideoInventory:
    if not path.is_file():
        raise ValueError(f"video inventory does not exist: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("video inventory must be a JSON object")
    if data.get("schema_version") != VIDEO_INVENTORY_SCHEMA:
        raise ValueError("unsupported Task 431 video inventory schema")
    rows = _validate_video_inventory_rows(
        data.get("videos"), inventory_parent=path.parent
    )
    canonical_document = {
        "schema_version": VIDEO_INVENTORY_SCHEMA,
        "videos": [rows[key] for key in sorted(rows)],
    }
    encoded = (
        json.dumps(
            canonical_document,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        + "\n"
    ).encode("utf-8")
    return VideoInventory(
        bytes=len(encoded),
        sha256=hashlib.sha256(encoded).hexdigest(),
        rows=rows,
    )


def _iter_candidates(
    gaze_stats: Iterable[SessionGazeStats],
    video_inventory: VideoInventory | None,
    *,
    source_identity_sha256: str,
    gaze_archive_sha256: str,
    video_links_content_sha256: str,
    video_links_uri_inventory_sha256: str,
    video_inventory_document_sha256: str | None,
    video_inventory_rows_sha256: str | None,
    links: dict[str, str],
) -> tuple[list[dict[str, Any]], int]:
    candidates: list[dict[str, Any]] = []
    complete_windows = 0
    for session in sorted(gaze_stats, key=lambda item: item.session_id):
        frame_limit = session.annotation_extent_frames
        if video_inventory is not None:
            frame_limit = min(
                frame_limit,
                video_inventory.rows[session.session_id]["num_frames"],
            )
        valid = set(session.valid_frame_indices)
        window_count = frame_limit // config.WINDOW_FRAMES
        complete_windows += window_count
        for window_index in range(window_count):
            start = window_index * config.WINDOW_STRIDE
            end = start + config.WINDOW_FRAMES
            valid_count = sum(frame in valid for frame in range(start, end))
            if valid_count < config.MINIMUM_VALID_GAZE_FRAMES:
                continue
            ordinal = len(candidates)
            inventory_row = (
                video_inventory.rows[session.session_id]
                if video_inventory is not None
                else None
            )
            candidates.append(
                {
                    "ordinal": ordinal,
                    "sample_id": f"{config.TASK_SLUG}_{ordinal:09d}",
                    "source_id": f"{session.session_id}:{start}:{end}",
                    "session_id": session.session_id,
                    "window_start_frame": start,
                    "window_end_frame_exclusive": end,
                    "valid_gaze_frames": valid_count,
                    "begaze_format": session.format_version,
                    "source_provenance": {
                        "source_identity_sha256": source_identity_sha256,
                        "gaze_archive_sha256": gaze_archive_sha256,
                        "video_links_content_sha256": video_links_content_sha256,
                        "video_links_uri_inventory_sha256": (
                            video_links_uri_inventory_sha256
                        ),
                        "video_inventory_document_sha256": (
                            video_inventory_document_sha256
                        ),
                        "video_inventory_rows_sha256": (
                            video_inventory_rows_sha256
                        ),
                        "source_video_sha256": (
                            inventory_row["sha256"]
                            if inventory_row is not None
                            else None
                        ),
                        "source_url_sha256": _text_sha256(links[session.session_id]),
                    },
                }
            )
    return candidates, complete_windows


def build_source_census(
    *,
    gaze_archive: Path,
    video_links: Path,
    video_inventory: VideoInventory | None = None,
    expected_sessions: int = config.EXPECTED_SESSIONS,
) -> dict[str, Any]:
    gaze_stats, gaze_snapshot = _inspect_gaze_snapshot(gaze_archive)
    links, link_snapshot = _load_video_link_snapshot(video_links)
    gaze_archive_identity = {
        "bytes": len(gaze_snapshot.content),
        "sha256": gaze_snapshot.sha256,
    }
    link_rows = [
        {"session_id": session_id, "source_url": links[session_id]}
        for session_id in sorted(links)
    ]
    video_links_identity = {
        "bytes": len(link_snapshot.content),
        "content_sha256": link_snapshot.sha256,
        "uri_inventory_sha256": _canonical_digest(link_rows),
        "rows": link_rows,
    }
    # Parsing and all persisted identities are now detached immutable values;
    # release the potentially large ZIP snapshot before candidate expansion.
    del gaze_snapshot, link_snapshot
    gaze_ids = {item.session_id for item in gaze_stats}
    link_ids = set(links)
    missing_gaze = sorted(link_ids - gaze_ids)
    missing_video_link = sorted(gaze_ids - link_ids)
    if len(gaze_ids) != expected_sessions or len(link_ids) != expected_sessions:
        raise ValueError(
            f"expected {expected_sessions} sessions, got "
            f"gaze={len(gaze_ids)} video_links={len(link_ids)}"
        )
    if missing_gaze or missing_video_link:
        raise ValueError(
            f"session pairing mismatch: missing_gaze={missing_gaze}, "
            f"missing_video_link={missing_video_link}"
        )
    inventory_complete = video_inventory is not None
    video_inventory_identity: dict[str, Any] | None = None
    if video_inventory is not None:
        if not isinstance(video_inventory, VideoInventory):
            raise TypeError(
                "video_inventory must be loaded with load_video_inventory so its "
                "document identity is bound"
            )
        if set(video_inventory.rows) != gaze_ids:
            raise ValueError("video inventory session set does not match gaze archive")
        for session_id, source_url in links.items():
            if video_inventory.rows[session_id].get("source_url") != source_url:
                raise ValueError(
                    f"{session_id}: video inventory source_url does not match "
                    "the official video-links manifest"
                )
        inventory_rows = [
            video_inventory.rows[key] for key in sorted(video_inventory.rows)
        ]
        video_inventory_identity = {
            "schema_version": VIDEO_INVENTORY_SCHEMA,
            "bytes": video_inventory.bytes,
            "document_sha256": video_inventory.sha256,
            "rows_sha256": _canonical_digest(inventory_rows),
            "rows": inventory_rows,
        }

    source_identity = {
        "dataset": config.DATASET_NAME,
        "gaze_archive": gaze_archive_identity,
        "video_links": video_links_identity,
        "video_inventory": video_inventory_identity,
    }
    source_identity_sha256 = _canonical_digest(source_identity)
    candidates, complete_windows = _iter_candidates(
        gaze_stats,
        video_inventory,
        source_identity_sha256=source_identity_sha256,
        gaze_archive_sha256=gaze_archive_identity["sha256"],
        video_links_content_sha256=video_links_identity["content_sha256"],
        video_links_uri_inventory_sha256=video_links_identity[
            "uri_inventory_sha256"
        ],
        video_inventory_document_sha256=(
            video_inventory_identity["document_sha256"]
            if video_inventory_identity is not None
            else None
        ),
        video_inventory_rows_sha256=(
            video_inventory_identity["rows_sha256"]
            if video_inventory_identity is not None
            else None
        ),
        links=links,
    )
    session_rows = []
    aggregate_states: Counter[str] = Counter()
    for session in gaze_stats:
        row = asdict(session)
        valid_indices = set(session.valid_frame_indices)
        row["window_valid_counts"] = [
            sum(
                frame in valid_indices
                for frame in range(start, start + config.WINDOW_FRAMES)
            )
            for start in range(
                0,
                (session.annotation_extent_frames // config.WINDOW_FRAMES)
                * config.WINDOW_FRAMES,
                config.WINDOW_STRIDE,
            )
        ]
        row.pop("valid_frame_indices")
        session_rows.append(row)
        aggregate_states.update(session.state_rows)

    result = {
        "schema_version": "task431-source-census/2",
        "task": {"id": config.TASK_ID, "name": config.TASK_NAME},
        "gate_a_design_status": "PASS",
        "status": "PASS" if inventory_complete else "BLOCKED_VIDEO_INVENTORY",
        "gate_b_source_inventory_ready": inventory_complete,
        "source": {
            "dataset": config.DATASET_NAME,
            "session_count": len(gaze_stats),
            "video_inventory_bound": inventory_complete,
            "identity": source_identity,
            "identity_sha256": source_identity_sha256,
        },
        "aggregate": {
            "source_rows": sum(item.source_rows for item in gaze_stats),
            "malformed_rows": sum(item.malformed_rows for item in gaze_stats),
            "annotation_extent_frames": sum(
                item.annotation_extent_frames for item in gaze_stats
            ),
            "frames_with_rows": sum(item.frames_with_rows for item in gaze_stats),
            "frames_with_valid_point": sum(
                item.frames_with_valid_point for item in gaze_stats
            ),
            "invalid_point_rows": sum(item.invalid_point_rows for item in gaze_stats),
            "state_rows": dict(sorted(aggregate_states.items())),
            "complete_windows": complete_windows,
            "eligible_candidates": len(candidates),
            "candidate_identity_sha256": _canonical_digest(candidates),
        },
        "candidate_contract": {
            "window_frames": config.WINDOW_FRAMES,
            "stride_frames": config.WINDOW_STRIDE,
            "minimum_valid_gaze_frames": config.MINIMUM_VALID_GAZE_FRAMES,
            "ordering": "session_id_then_window_start",
        },
        "sessions": session_rows,
        "candidates": candidates,
        "blockers": []
        if inventory_complete
        else [
            "Complete immutable 86-video inventory is absent; candidate frame "
            "limits currently use gaze annotation extents and are not exact Full units."
        ],
    }
    result["census_sha256"] = _canonical_digest(result)
    return result
