"""Deterministic, fail-closed same-view source binding for GigaHands hand sequences."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .camera import CameraCalibration


STEM_PATTERN = re.compile(r"^(brics-odroid-\d{3}_cam[01])_(\d+)$")


@dataclass(frozen=True)
class SameViewSource:
    """One exact RGB/timestamp/bilateral-2D/calibration binding."""

    camera_name: str
    stem: str
    video_path: Path
    timestamp_path: Path
    left_keypoints_path: Path | None
    right_keypoints_path: Path | None
    frame_count: int
    calibration: CameraCalibration


@dataclass(frozen=True)
class SourceExclusion:
    """Stable resolver exclusion suitable for a later generation ledger."""

    stem: str
    reason: str


@dataclass(frozen=True)
class SameViewResolution:
    candidates: tuple[SameViewSource, ...]
    exclusions: tuple[SourceExclusion, ...]


def _file_sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def _strict_line_count(path: Path) -> int:
    try:
        lines = path.read_text().splitlines()
    except (OSError, UnicodeError) as exc:
        raise ValueError(f"cannot read source text file: {path}") from exc
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"source text file is empty or contains blank rows: {path}")
    return len(lines)


def _keypoint_files(root: Path) -> dict[str, Path]:
    if not root.is_dir():
        raise ValueError(f"keypoint directory does not exist: {root}")
    result = {}
    for path in sorted(root.glob("*.jsonl")):
        if path.stem in result:
            raise ValueError(f"duplicate keypoint stem: {path.stem}")
        result[path.stem] = path
    return result


def bind_explicit_same_view_source(
    *,
    video_path: Path,
    timestamp_path: Path,
    camera_name: str,
    calibrations: Iterable[CameraCalibration],
    expected_frame_count: int,
    expected_video_sha256: str,
    expected_timestamp_sha256: str,
) -> SameViewSource:
    """Bind a Full source already sealed by the independent visual audit.

    The Full hand release has no per-camera 2D keypoints. Formal Full generation
    therefore consumes the exact camera/video/timestamp identity from that audit.
    """

    video_path = Path(video_path).resolve()
    timestamp_path = Path(timestamp_path).resolve()
    match = STEM_PATTERN.fullmatch(video_path.stem)
    if match is None or match.group(1) != camera_name:
        raise ValueError("explicit RGB stem does not match the selected camera")
    if timestamp_path != video_path.with_suffix(".txt"):
        raise ValueError("explicit RGB and timestamp paths must share one exact stem")
    if not video_path.is_file() or not timestamp_path.is_file():
        raise ValueError("explicit RGB source files do not both exist")
    if (
        isinstance(expected_frame_count, bool)
        or not isinstance(expected_frame_count, int)
        or expected_frame_count < 1
        or _strict_line_count(timestamp_path) != expected_frame_count
    ):
        raise ValueError("explicit RGB timestamp frame count mismatch")
    expected_hashes = (expected_video_sha256, expected_timestamp_sha256)
    if any(
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
        for value in expected_hashes
    ):
        raise ValueError("explicit RGB expected hashes must be lowercase SHA-256")
    if _file_sha256(video_path) != expected_video_sha256:
        raise ValueError("explicit RGB video hash mismatch")
    if _file_sha256(timestamp_path) != expected_timestamp_sha256:
        raise ValueError("explicit RGB timestamp hash mismatch")
    matches = [calibration for calibration in calibrations if calibration.name == camera_name]
    if len(matches) != 1:
        raise ValueError("explicit RGB camera must have exactly one calibration")
    return SameViewSource(
        camera_name=camera_name,
        stem=video_path.stem,
        video_path=video_path,
        timestamp_path=timestamp_path,
        left_keypoints_path=None,
        right_keypoints_path=None,
        frame_count=expected_frame_count,
        calibration=matches[0],
    )


def resolve_same_view_sources(
    hand_sequence_root: Path,
    *,
    sequence_id: int,
    calibrations: Iterable[CameraCalibration],
    camera_order: Iterable[str],
    rgb_sequence_root: Path | None = None,
) -> SameViewResolution:
    """Resolve candidates in authoritative camera order without basename or timestamp guessing."""

    if isinstance(sequence_id, bool) or not isinstance(sequence_id, int) or sequence_id < 0:
        raise ValueError("sequence ID must be a non-negative integer")
    root = Path(hand_sequence_root)
    if not root.is_dir():
        raise ValueError(f"hand sequence root does not exist: {root}")
    video_root = (
        root / "rgb_vid" if rgb_sequence_root is None else Path(rgb_sequence_root)
    )
    sequence_key = f"{sequence_id:03d}"
    left = _keypoint_files(root / "keypoints_2d" / "left" / sequence_key)
    right = _keypoint_files(root / "keypoints_2d" / "right" / sequence_key)
    if not left and not right:
        raise ValueError("bilateral keypoint directories contain no JSONL files")

    calibration_by_name = {}
    for calibration in calibrations:
        if calibration.name in calibration_by_name:
            raise ValueError(f"duplicate calibration camera: {calibration.name}")
        calibration_by_name[calibration.name] = calibration
    order = tuple(camera_order)
    if not order or len(set(order)) != len(order) or any(not name for name in order):
        raise ValueError("camera order must be non-empty, unique, and contain non-empty names")
    missing_calibrations = [name for name in order if name not in calibration_by_name]
    if missing_calibrations:
        raise ValueError(f"camera order contains cameras without calibration: {missing_calibrations}")
    order_index = {name: index for index, name in enumerate(order)}

    candidates = []
    exclusions = []
    for stem in sorted(set(left) | set(right)):
        match = STEM_PATTERN.fullmatch(stem)
        if match is None:
            exclusions.append(SourceExclusion(stem=stem, reason="invalid_stem"))
            continue
        camera_name = match.group(1)
        if stem not in left:
            exclusions.append(SourceExclusion(stem=stem, reason="missing_left_keypoints"))
            continue
        if stem not in right:
            exclusions.append(SourceExclusion(stem=stem, reason="missing_right_keypoints"))
            continue
        if camera_name not in order_index:
            exclusions.append(SourceExclusion(stem=stem, reason="camera_not_in_authoritative_order"))
            continue
        video_path = video_root / camera_name / f"{stem}.mp4"
        timestamp_path = video_path.with_suffix(".txt")
        if not video_path.is_file():
            exclusions.append(SourceExclusion(stem=stem, reason="missing_exact_rgb"))
            continue
        if not timestamp_path.is_file():
            exclusions.append(SourceExclusion(stem=stem, reason="missing_exact_timestamp_sidecar"))
            continue
        try:
            counts = (
                _strict_line_count(timestamp_path),
                _strict_line_count(left[stem]),
                _strict_line_count(right[stem]),
            )
        except ValueError:
            exclusions.append(SourceExclusion(stem=stem, reason="invalid_source_text"))
            continue
        if len(set(counts)) != 1:
            exclusions.append(SourceExclusion(stem=stem, reason="frame_count_mismatch"))
            continue
        candidates.append(
            SameViewSource(
                camera_name=camera_name,
                stem=stem,
                video_path=video_path,
                timestamp_path=timestamp_path,
                left_keypoints_path=left[stem],
                right_keypoints_path=right[stem],
                frame_count=counts[0],
                calibration=calibration_by_name[camera_name],
            )
        )

    candidates.sort(key=lambda item: (order_index[item.camera_name], item.stem))
    exclusions.sort(key=lambda item: (item.stem, item.reason))
    return SameViewResolution(candidates=tuple(candidates), exclusions=tuple(exclusions))
