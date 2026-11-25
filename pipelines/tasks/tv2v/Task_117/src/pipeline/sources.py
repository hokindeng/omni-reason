"""Discover and read TUM VI sequences from extracted folders or official TAR files."""
from __future__ import annotations

import re
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List

import cv2
import numpy as np
import yaml

from .config import (
    PRODUCTION_SEQUENCES,
    RAW_ARCHIVE_KEY_PREFIX,
    RAW_S3_URI,
    SOURCE_FRAME_SHAPE,
)


_SEQUENCE_RE = re.compile(r"^dataset-(.+?)_1024_16$")


@dataclass
class Calibration:
    intrinsics: List[float]
    distortion_coeffs: List[float]
    resolution: List[int]
    distortion_model: str


@dataclass
class SequenceSource:
    name: str
    location: str
    raw_archive_key: str
    frame_names: List[str]
    calibration: Calibration
    read_frame: Callable[[str], np.ndarray]
    close: Callable[[], None] = lambda: None


def canonical_raw_archive_key(sequence_name: str) -> str:
    if sequence_name not in PRODUCTION_SEQUENCES:
        raise ValueError(f"Sequence is outside the approved Raw scope: {sequence_name}")
    return (
        f"{RAW_ARCHIVE_KEY_PREFIX}/"
        f"dataset-{sequence_name}_1024_16.tar"
    )


def canonical_raw_s3_uri(sequence_name: str) -> str:
    return f"{RAW_S3_URI}{canonical_raw_archive_key(sequence_name)}"


def _is_production_sequence(name: str) -> bool:
    return name in PRODUCTION_SEQUENCES


def _parse_calibration(raw: bytes, camera: str) -> Calibration:
    document = yaml.safe_load(raw)
    if camera not in document:
        raise ValueError(f"Calibration does not contain {camera}")
    values = document[camera]
    if values.get("camera_model") != "pinhole":
        raise ValueError(f"Unsupported camera model: {values.get('camera_model')}")
    if values.get("distortion_model") != "equidistant":
        raise ValueError(
            f"Unsupported distortion model: {values.get('distortion_model')}"
        )
    return Calibration(
        intrinsics=[float(value) for value in values["intrinsics"]],
        distortion_coeffs=[float(value) for value in values["distortion_coeffs"]],
        resolution=[int(value) for value in values["resolution"]],
        distortion_model=values["distortion_model"],
    )


def _decode_png(raw: bytes, label: str) -> np.ndarray:
    frame = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if frame is None:
        raise ValueError(f"Could not decode frame {label}")
    return _validate_frame_contract(frame, label)


def _validate_frame_contract(frame: np.ndarray, label: str) -> np.ndarray:
    if frame.ndim != 2:
        raise ValueError(
            f"Frame {label} must be single-channel, got shape {frame.shape}"
        )
    if frame.shape != SOURCE_FRAME_SHAPE:
        raise ValueError(
            f"Frame {label} must have shape {SOURCE_FRAME_SHAPE}, got {frame.shape}"
        )
    if frame.dtype != np.uint16:
        raise ValueError(
            f"Frame {label} must have dtype uint16, got {frame.dtype}"
        )
    return frame


def _from_directory(root: Path, camera: str) -> SequenceSource:
    match = _SEQUENCE_RE.match(root.name)
    if not match:
        raise ValueError(f"Not a TUM VI sequence directory: {root}")
    calibration_path = root / "dso" / "camchain.yaml"
    frame_dir = root / "mav0" / camera / "data"
    frame_paths = sorted(frame_dir.glob("*.png"))
    if not calibration_path.is_file() or not frame_paths:
        raise ValueError(f"Incomplete TUM VI sequence: {root}")
    calibration = _parse_calibration(calibration_path.read_bytes(), camera)
    by_name = {path.name: path for path in frame_paths}

    def read_frame(name: str) -> np.ndarray:
        frame = cv2.imread(str(by_name[name]), cv2.IMREAD_UNCHANGED)
        if frame is None:
            raise ValueError(f"Could not decode frame {by_name[name]}")
        return _validate_frame_contract(frame, str(by_name[name]))

    return SequenceSource(
        name=match.group(1),
        location=str(root),
        raw_archive_key=canonical_raw_archive_key(match.group(1)),
        frame_names=sorted(by_name),
        calibration=calibration,
        read_frame=read_frame,
    )


def _from_tar(path: Path, camera: str) -> SequenceSource:
    archive_stem = path.name[:-4] if path.name.endswith(".tar") else path.stem
    match = _SEQUENCE_RE.match(archive_stem)
    if not match:
        raise ValueError(f"Not a TUM VI archive: {path}")
    archive = tarfile.open(path, "r")
    members = {member.name: member for member in archive.getmembers() if member.isfile()}
    calibration_names = [name for name in members if name.endswith("/dso/camchain.yaml")]
    suffix = f"/mav0/{camera}/data/"
    frame_members = {
        name.rsplit("/", 1)[-1]: member
        for name, member in members.items()
        if suffix in name and name.endswith(".png")
    }
    if len(calibration_names) != 1 or not frame_members:
        archive.close()
        raise ValueError(f"Incomplete TUM VI archive: {path}")
    calibration_file = archive.extractfile(members[calibration_names[0]])
    if calibration_file is None:
        archive.close()
        raise ValueError(f"Cannot read calibration in {path}")
    calibration = _parse_calibration(calibration_file.read(), camera)

    def read_frame(name: str) -> np.ndarray:
        handle = archive.extractfile(frame_members[name])
        if handle is None:
            raise ValueError(f"Cannot read {name} from {path}")
        return _decode_png(handle.read(), f"{path}:{name}")

    return SequenceSource(
        name=match.group(1),
        location=str(path),
        raw_archive_key=canonical_raw_archive_key(match.group(1)),
        frame_names=sorted(frame_members),
        calibration=calibration,
        read_frame=read_frame,
        close=archive.close,
    )


def discover_sequences(
    dataset_root: Path, camera: str = "cam0", sequence_filter: str | None = None
) -> List[SequenceSource]:
    """Return production sequences, preferring extracted folders over duplicate TARs."""
    dataset_root = Path(dataset_root).expanduser().resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"Dataset root does not exist: {dataset_root}")

    candidates = {}
    directory_roots = sorted(
        path.parent.parent.parent
        for path in dataset_root.rglob(f"mav0/{camera}/data")
        if path.is_dir()
    )
    for root in directory_roots:
        match = _SEQUENCE_RE.match(root.name)
        if match and _is_production_sequence(match.group(1)):
            candidates[match.group(1)] = ("directory", root)
    for path in sorted(dataset_root.rglob("dataset-*_1024_16.tar")):
        match = _SEQUENCE_RE.match(path.name[:-4])
        if not match or not _is_production_sequence(match.group(1)):
            continue
        candidates.setdefault(match.group(1), ("tar", path))

    if sequence_filter:
        candidates = {
            name: candidate
            for name, candidate in candidates.items()
            if sequence_filter.lower() in name.lower()
        }
    if not candidates:
        raise FileNotFoundError(
            f"No production TUM VI 1024_16 sequences found under {dataset_root}"
        )

    result = []
    for name in sorted(candidates):
        kind, path = candidates[name]
        result.append(
            _from_directory(path, camera) if kind == "directory" else _from_tar(path, camera)
        )
    return result
