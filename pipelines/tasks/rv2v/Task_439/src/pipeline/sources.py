"""Strict, privacy-safe discovery and parsing for the official RPAL water archive."""

from __future__ import annotations

import csv
import hashlib
import re
import shutil
import struct
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, ZipInfo

import numpy as np

from .config import (
    EXPECTED_ELIGIBLE_WATER_TRIALS,
    EXPECTED_WATER_TRIALS,
    MAX_SENSOR_EDGE_HOLD_MS,
    WATER_ARCHIVE_BYTES,
    WATER_ARCHIVE_SHA256,
)

PAIR_RE = re.compile(r"^water_cup_(\d+)_container_(\d+)(?:_.*)?$")
TRIAL_RE = re.compile(r"^t(\d+)$")
REQUIRED_SUFFIXES = (
    "pscolor.avi",
    "psframe.csv",
    "mini40.csv",
    "mini40_initial.csv",
    "mini40_final.csv",
    "patriot.csv",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class Candidate:
    ordinal: int
    cup_id: int
    container_id: int
    trial_number: int
    member_hash: str
    pair_hash: str
    video_member: str
    psframe_member: str
    force_member: str
    initial_member: str
    final_member: str
    pose_member: str
    empty_member: str

    @property
    def public_source_id(self) -> str:
        return f"water-{self.member_hash[:20]}"


def _is_payload(info: ZipInfo) -> bool:
    parts = PurePosixPath(info.filename).parts
    return not info.is_dir() and "__MACOSX" not in parts and not PurePosixPath(info.filename).name.startswith("._")


def _time_bounds(zf: ZipFile, member: str) -> tuple[float, float, int]:
    lines = zf.read(member).decode("utf-8-sig").splitlines()
    if len(lines) < 3:
        raise ValueError(f"timeseries has fewer than two observations: {member}")
    first = next(csv.reader([lines[1]]))
    last = next(csv.reader([lines[-1]]))
    return float(first[0]), float(last[0]), len(lines) - 1


def _avi_declared_frames(zf: ZipFile, member: str) -> int | None:
    with zf.open(member) as handle:
        header = handle.read(1024 * 1024)
    offset = header.find(b"avih")
    if offset < 0 or offset + 28 > len(header):
        return None
    return int(struct.unpack_from("<I", header, offset + 24)[0])


def _coverage_gap_ms(zf: ZipFile, values: dict[str, object]) -> float:
    video_start, video_end, _ = _time_bounds(zf, str(values["psframe_member"]))
    gaps = [0.0]
    for key in ("force_member", "pose_member"):
        sensor_start, sensor_end, _ = _time_bounds(zf, str(values[key]))
        gaps.extend((sensor_start - video_start, video_end - sensor_end))
    return max(gaps)


def discover_candidates_with_report(raw_dir: Path) -> tuple[Path, list[Candidate], dict[str, object]]:
    archive = Path(raw_dir).expanduser().resolve() / "water.zip"
    if archive.stat().st_size != WATER_ARCHIVE_BYTES or sha256_file(archive) != WATER_ARCHIVE_SHA256:
        raise ValueError("water.zip does not match the frozen official Raw object")
    with ZipFile(archive) as zf:
        infos = {info.filename: info for info in zf.infolist() if _is_payload(info)}
        videos = sorted(name for name in infos if name.endswith("pscolor.avi"))
        staged: list[tuple[tuple[int, int, str, int, str], dict[str, object]]] = []
        for video in videos:
            path = PurePosixPath(video)
            if len(path.parts) < 3:
                raise ValueError(f"unexpected member layout: {video}")
            pair, trial = path.parts[-3], path.parts[-2]
            pair_match, trial_match = PAIR_RE.fullmatch(pair), TRIAL_RE.fullmatch(trial)
            if pair_match is None or trial_match is None:
                raise ValueError(f"unexpected pair/trial identity: {video}")
            stem = video[: -len("pscolor.avi")]
            members = {suffix: stem + suffix for suffix in REQUIRED_SUFFIXES}
            missing = [name for name in members.values() if name not in infos or infos[name].file_size <= 0]
            pair_root = str(path.parent.parent)
            empty = [name for name in infos if str(PurePosixPath(name).parent) == pair_root and name.endswith(".txt")]
            if missing or len(empty) != 1:
                raise ValueError(f"incomplete trial payload: {video}; missing={missing}; empty={len(empty)}")
            member_hash = hashlib.sha256(video.encode("utf-8")).hexdigest()
            pair_hash = hashlib.sha256(pair_root.encode("utf-8")).hexdigest()
            cup_id, container_id = map(int, pair_match.groups())
            trial_number = int(trial_match.group(1))
            values = {
                "cup_id": cup_id,
                "container_id": container_id,
                "trial_number": trial_number,
                "member_hash": member_hash,
                "pair_hash": pair_hash,
                "video_member": video,
                "psframe_member": members["psframe.csv"],
                "force_member": members["mini40.csv"],
                "initial_member": members["mini40_initial.csv"],
                "final_member": members["mini40_final.csv"],
                "pose_member": members["patriot.csv"],
                "empty_member": empty[0],
            }
            staged.append(((cup_id, container_id, pair_hash, trial_number, member_hash), values))
        if len(staged) != EXPECTED_WATER_TRIALS:
            raise ValueError(f"expected {EXPECTED_WATER_TRIALS} water trials, found {len(staged)}")
        eligible: list[dict[str, object]] = []
        excluded: list[dict[str, object]] = []
        for _, values in sorted(staged):
            gap = _coverage_gap_ms(zf, values)
            _, _, synchronized_frames = _time_bounds(zf, str(values["psframe_member"]))
            declared_frames = _avi_declared_frames(zf, str(values["video_member"]))
            public_source_id = f"water-{str(values['member_hash'])[:20]}"
            if gap > MAX_SENSOR_EDGE_HOLD_MS:
                excluded.append({
                    "public_source_id": public_source_id,
                    "reason": "sensor_coverage_gap_exceeds_limit",
                    "maximum_gap_ms": round(gap, 3),
                })
            elif declared_frames != synchronized_frames or declared_frames == 0:
                excluded.append({
                    "public_source_id": public_source_id,
                    "reason": "avi_declared_frame_count_mismatch",
                    "declared_frames": declared_frames,
                    "synchronized_frames": synchronized_frames,
                })
            else:
                eligible.append(values)
    if len(eligible) != EXPECTED_ELIGIBLE_WATER_TRIALS:
        raise ValueError(
            f"expected {EXPECTED_ELIGIBLE_WATER_TRIALS} eligible water trials, found {len(eligible)}"
        )
    candidates = [Candidate(ordinal=index, **values) for index, values in enumerate(eligible)]
    report = {
        "source_water_trial_count": len(staged),
        "eligible_candidate_count": len(candidates),
        "maximum_sensor_edge_hold_ms": MAX_SENSOR_EDGE_HOLD_MS,
        "excluded": excluded,
    }
    return archive, candidates, report


def discover_candidates(raw_dir: Path) -> tuple[Path, list[Candidate]]:
    archive, candidates, _ = discover_candidates_with_report(raw_dir)
    return archive, candidates


def extract_member(zf: ZipFile, member: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zf.open(member) as source, destination.open("wb") as target:
        shutil.copyfileobj(source, target, length=8 * 1024 * 1024)


def read_timeseries(zf: ZipFile, member: str, expected_columns: int) -> tuple[int, np.ndarray]:
    rows = list(csv.reader(zf.read(member).decode("utf-8-sig").splitlines()))
    if not rows or len(rows[0]) != 1:
        raise ValueError(f"missing single-value start time: {member}")
    data = np.asarray([[float(value) for value in row] for row in rows[1:]], dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != expected_columns or not np.isfinite(data).all():
        raise ValueError(f"invalid {expected_columns}-column timeseries: {member}")
    if len(data) < 2 or np.any(np.diff(data[:, 0]) < 0):
        raise ValueError(f"timestamps are not monotonic: {member}")
    return int(rows[0][0]), data


def read_vector(zf: ZipFile, member: str, expected_values: int = 6) -> np.ndarray:
    rows = list(csv.reader(zf.read(member).decode("utf-8-sig").splitlines()))
    values = np.asarray([float(row[0]) for row in rows], dtype=np.float64)
    if values.shape != (expected_values,) or not np.isfinite(values).all():
        raise ValueError(f"invalid {expected_values}-value vector: {member}")
    return values
