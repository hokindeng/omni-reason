#!/usr/bin/env python3
"""Prepare exactly 1,000 strict real Task 37 source blocks before S3 version binding."""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import date, datetime
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tarfile
import tempfile
from typing import Any, Iterable
import zipfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (  # noqa: E402
    MAX_BLACK_FRACTION,
    MAX_FULL_SSIM,
    MAX_MEAN_LUMA,
    MAX_SIDE_SSIM,
    MAX_WHITE_FRACTION,
    MIN_FULL_MAD,
    MIN_FULL_SPAN_SECONDS,
    MIN_MEAN_LUMA,
    MIN_SIDE_MAD,
    MIN_SIDE_SPAN_SECONDS,
    NUM_FRAMES,
    RAW_PREFIX,
    TARGET_SAMPLE_COUNT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import (  # noqa: E402
    FrameDecodeError,
    SOURCE_FRAME_POLICY,
    _probe_image,
    compute_sample_quality,
)


CATALOG_SCHEMA = "task37-source-catalog/1"
PREINVENTORY_SCHEMA = "task37-recorded-regime-preinventory/3"
FRAME_COUNT = NUM_FRAMES * 2
CATALOG_RECORD_RELATIVE_KEY = "records/source_catalog-v4.json"
DATASET_CARD_RECORD_RELATIVE_KEY = "records/DATASET_CARD-v4.md"

HOYER_PATTERN = re.compile(
    r"(?:^|/)(?P<fov>fov-[0-9]+)/(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})_"
    r"(?P<hm>[0-9]{4})_[^/]+\.(?:jpg|jpeg)$",
    re.IGNORECASE,
)
ABER_PATTERN = re.compile(
    r"^images_and_annotations/(?P<tray>PSI_Tray[0-9]+)/tv/"
    r"(?P<name>PSI_Tray[0-9]+_(?P<date>[0-9]{4}-[0-9]{2}-[0-9]{2})--"
    r"(?P<hms>[0-9]{2}-[0-9]{2}-[0-9]{2})_top\.png)$",
    re.IGNORECASE,
)
INRAE_PATTERN = re.compile(
    r"^(?P<trial>ID-[0-9]{2})/(?P<start>[0-9]{4}-[0-9]{2}-[0-9]{2})/"
    r"(?P<camera>INTEL[0-9]+)/Color/color_al_(?P<date>[0-9]{4}_[0-9]{2}_[0-9]{2})_"
    r"(?P<hour>[0-9]{2})_(?P<minute>[0-9]{2})\.png$",
    re.IGNORECASE,
)
HORTI_2024_PATTERN = re.compile(
    r"^2023-2025 Tomato dataset/2024/2024/2024(?:09|10|11)/images/"
    r"(?P<zone>[^/]+)/(?P<epoch>[0-9]{10})_[^/]+\.jpg$",
    re.IGNORECASE,
)
HORTI_TIME_ZONE = ZoneInfo("Asia/Shanghai")

INRAE_ALLOWED: dict[str, set[tuple[str, str]]] = {
    "ID-01": {("2022-01-14", "INTEL4"), ("2022-01-14", "INTEL7")},
    "ID-02": {("2022-03-15", f"INTEL{i}") for i in (4, 5, 6, 7, 9, 10)},
    "ID-03": {("2022-03-29", f"INTEL{i}") for i in (4, 5, 6, 7, 9, 10)},
    "ID-04": {("2022-04-12", f"INTEL{i}") for i in (6, 9)},
    "ID-05": {("2022-05-17", f"INTEL{i}") for i in (4, 5, 6, 7, 9, 10)},
    "ID-06": {("2022-09-02", f"INTEL{i}") for i in (4, 5, 6, 7, 9, 10)},
    "ID-07": {
        *(("2022-09-16", f"INTEL{i}") for i in (4, 9)),
        *(("2022-09-22", f"INTEL{i}") for i in (5, 6, 8)),
        *(("2022-09-29", f"INTEL{i}") for i in (4, 9)),
        *(("2022-10-06", f"INTEL{i}") for i in (5, 6, 8)),
    },
    "ID-08": {
        *(("2022-10-20", f"INTEL{i}") for i in (3, 4, 5, 6)),
        *(("2022-10-26", f"INTEL{i}") for i in (7, 8, 9, 10)),
    },
    "ID-09": {("2022-11-08", f"INTEL{i}") for i in range(3, 11)},
    "ID-10": {("2022-12-01", f"INTEL{i}") for i in range(3, 11)},
    "ID-11": {("2022-12-13", f"INTEL{i}") for i in range(3, 11)},
}


def _hashes(path: Path) -> tuple[str, str]:
    md5 = hashlib.md5(usedforsecurity=False)
    sha256 = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            md5.update(block)
            sha256.update(block)
    return md5.hexdigest(), sha256.hexdigest()


def _sha256(path: Path) -> str:
    return _hashes(path)[1]


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-.")
    if not cleaned:
        raise ValueError(f"cannot derive safe name from {value!r}")
    return cleaned


def _split(release_id: str, sequence_id: str) -> str:
    bucket = int(hashlib.sha256(f"{release_id}:{sequence_id}".encode()).hexdigest(), 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def _quality_pass(frame_quality: list[dict[str, Any]], sample_quality: dict[str, float]) -> str | None:
    for index, quality in enumerate(frame_quality):
        if not MIN_MEAN_LUMA <= quality["mean_luma"] <= MAX_MEAN_LUMA:
            return f"frame {index} mean luma outside [{MIN_MEAN_LUMA},{MAX_MEAN_LUMA}]"
        if quality["black_fraction"] > MAX_BLACK_FRACTION:
            return f"frame {index} black fraction exceeds {MAX_BLACK_FRACTION}"
        if quality["white_fraction"] > MAX_WHITE_FRACTION:
            return f"frame {index} white fraction exceeds {MAX_WHITE_FRACTION}"
    if len({quality["decoded_pixel_sha256"] for quality in frame_quality}) != FRAME_COUNT:
        return "decoded-identical frame inside candidate"
    if sample_quality["input_first_last_ssim"] >= MAX_SIDE_SSIM:
        return "Input first/last SSIM is static"
    if sample_quality["input_first_last_mad"] < MIN_SIDE_MAD:
        return "Input first/last MAD is static"
    if sample_quality["target_first_last_ssim"] >= MAX_SIDE_SSIM:
        return "Target first/last SSIM is static"
    if sample_quality["target_first_last_mad"] < MIN_SIDE_MAD:
        return "Target first/last MAD is static"
    if sample_quality["full_first_last_ssim"] >= MAX_FULL_SSIM:
        return "full first/last SSIM is static"
    if sample_quality["full_first_last_mad"] < MIN_FULL_MAD:
        return "full first/last MAD is static"
    return None


def _copy_exact(source: Path, destination: Path, expected_sha256: str) -> None:
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size or _sha256(destination) != expected_sha256:
            raise ValueError(f"existing Raw frame differs: {destination}")
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open("rb") as input_stream, destination.open("xb") as output_stream:
        shutil.copyfileobj(input_stream, output_stream, length=1024 * 1024)


def _record_file(path: Path, relative_key: str) -> dict[str, Any]:
    probe = _probe_image(path)
    if probe["codec_name"] not in {"mjpeg", "png"}:
        raise ValueError(f"source frame is not JPEG/PNG: {path}")
    return {
        "relative_key": relative_key,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "width": probe["width"],
        "height": probe["height"],
    }


def _record_prompt_source(release: dict[str, Any], raw_root: Path) -> dict[str, Any]:
    relative_key = f"sources/{release['release_id']}/records/source-record.json"
    path = raw_root / relative_key
    text = json.dumps(release, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding="utf-8") != text:
        raise ValueError(f"existing source record differs: {path}")
    if not path.exists():
        path.write_text(text, encoding="utf-8")
    return {
        "relative_key": relative_key,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "locator": release["record_locator"],
    }


def _archive_record(release: dict[str, Any], raw_root: Path) -> tuple[Path, dict[str, Any]]:
    base = release.get("raw_subprefix") or f"sources/{release['release_id']}"
    relative_key = f"{str(base).rstrip('/')}/upstream/{release['archive_filename']}"
    path = raw_root / relative_key
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != release["archive_bytes"]:
        raise ValueError(f"archive size mismatch: {path}")
    md5, sha256 = _hashes(path)
    if md5 != release["archive_md5"]:
        raise ValueError(f"archive MD5 mismatch: {path}")
    expected_sha256 = release.get("archive_sha256")
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f"archive SHA-256 mismatch: {path}")
    return path, {
        "relative_key": relative_key,
        "bytes": path.stat().st_size,
        "md5": md5,
        "sha256": sha256,
    }


def _datetime_hoyer(match: re.Match[str]) -> datetime:
    return datetime.strptime(match.group("date") + match.group("hm"), "%Y-%m-%d%H%M")


def _datetime_aber(match: re.Match[str]) -> datetime:
    return datetime.strptime(match.group("date") + match.group("hms"), "%Y-%m-%d%H-%M-%S")


def _datetime_inrae(match: re.Match[str]) -> datetime:
    return datetime.strptime(
        match.group("date") + match.group("hour") + match.group("minute"),
        "%Y_%m_%d%H%M",
    )


def _datetime_horti_2024(match: re.Match[str]) -> datetime:
    return datetime.fromtimestamp(
        int(match.group("epoch")),
        tz=HORTI_TIME_ZONE,
    ).replace(tzinfo=None)


def _horti_2024_sequences(
    release: dict[str, Any], archive: zipfile.ZipFile
) -> dict[str, list[tuple[datetime, str, zipfile.ZipInfo]]]:
    zone_treatments = release.get("zone_treatments")
    if not isinstance(zone_treatments, dict) or not zone_treatments:
        raise ValueError("Horti 2024 zone treatment map is missing")
    start = datetime.fromisoformat(release["acquisition_start"])
    end = datetime.fromisoformat(release["acquisition_end"])
    if start > end:
        raise ValueError("Horti 2024 acquisition window is reversed")
    sequences: dict[str, list[tuple[datetime, str, zipfile.ZipInfo]]] = defaultdict(list)
    matched_members: set[str] = set()
    for info in archive.infolist():
        if info.is_dir():
            continue
        match = HORTI_2024_PATTERN.fullmatch(info.filename)
        if not match:
            continue
        zone = match.group("zone")
        if zone not in zone_treatments:
            raise ValueError(f"unmapped Horti 2024 camera zone: {zone}")
        timestamp = _datetime_horti_2024(match)
        if not start <= timestamp <= end:
            continue
        if info.filename in matched_members:
            raise ValueError("Horti 2024 archive repeats an eligible member name")
        matched_members.add(info.filename)
        sequences[zone].append((timestamp, info.filename, info))
    if set(sequences) != set(zone_treatments):
        missing = sorted(set(zone_treatments) - set(sequences))
        raise ValueError(f"Horti 2024 camera zones are missing: {missing}")
    for zone, frames in sequences.items():
        frames.sort(key=lambda item: (item[0], item[1]))
        if len({timestamp for timestamp, _, _ in frames}) != len(frames):
            raise ValueError(f"duplicate timestamp in Horti 2024 zone {zone}")
    return dict(sorted(sequences.items()))


def _horti_2024_blocks(
    release: dict[str, Any],
    sequences: dict[str, list[tuple[datetime, str, zipfile.ZipInfo]]],
) -> Iterable[
    tuple[str, int, date, list[tuple[datetime, str, zipfile.ZipInfo]]]
]:
    event_dates = [date.fromisoformat(value) for value in release.get("event_dates", [])]
    if event_dates != sorted(set(event_dates)) or not event_dates:
        raise ValueError("Horti 2024 event dates must be unique and chronological")
    planned_members: set[str] = set()
    for zone, frames in sorted(sequences.items()):
        for event_index, event_date in enumerate(event_dates):
            before = [item for item in frames if item[0].date() < event_date][-NUM_FRAMES:]
            after = [item for item in frames if item[0].date() > event_date][:NUM_FRAMES]
            block = before + after
            if len(before) != NUM_FRAMES or len(after) != NUM_FRAMES:
                raise ValueError(
                    f"incomplete Horti 2024 event block: zone={zone} event={event_date}"
                )
            member_names = {member_name for _, member_name, _ in block}
            if len(member_names) != FRAME_COUNT:
                raise ValueError("Horti 2024 event block repeats an archive member")
            overlap = planned_members.intersection(member_names)
            if overlap:
                raise ValueError(
                    "Horti 2024 event plan reuses archive members across samples"
                )
            planned_members.update(member_names)
            yield zone, event_index, event_date, block


def _horti_2024_prompt_summary(
    release: dict[str, Any], zone: str, event_date: date
) -> tuple[str, dict[str, Any]]:
    treatment_codes = release["zone_treatments"][zone]
    if not isinstance(treatment_codes, list) or len(treatment_codes) != 2:
        raise ValueError(f"Horti 2024 zone requires exactly two treatment codes: {zone}")
    formulas = release.get("treatment_formulas")
    if not isinstance(formulas, dict):
        raise ValueError("Horti 2024 treatment formulas are missing")
    try:
        formula_text = "; ".join(
            f"{code}: {formulas[code]}" for code in treatment_codes
        )
    except KeyError as error:
        raise ValueError(f"Horti 2024 treatment formula is missing: {error}") from error
    interval = release["fertilizer_interval_days"]
    planting_date = release["planting_date"]
    summary = (
        f"Tomato plants visible in camera zone {zone} use source-recorded treatments "
        f"{' and '.join(treatment_codes)}. After the recorded {planting_date} planting, "
        f"fertilizer was applied every {interval} days; this sample excludes and brackets "
        f"the derived {event_date.isoformat()} application date. The source formulation "
        f"table records {formula_text}; the table does not state units for these values"
    )
    return summary, {
        "event_date": event_date.isoformat(),
        "event_boundary_derivation": (
            f"{planting_date} planting date plus integer multiples of {interval} days"
        ),
        "treatment_codes": treatment_codes,
        "fertilizer_interval_days": interval,
        "planting_date": planting_date,
    }


def _zip_sequences(
    release: dict[str, Any], archive: zipfile.ZipFile
) -> dict[str, list[tuple[datetime, str, zipfile.ZipInfo]]]:
    sequences: dict[str, list[tuple[datetime, str, zipfile.ZipInfo]]] = defaultdict(list)
    for info in archive.infolist():
        if info.is_dir():
            continue
        name = info.filename
        if release["kind"] == "hoyer_zip":
            match = HOYER_PATTERN.search(name)
            if match:
                sequence_id = match.group("fov").lower()
                sequences[sequence_id].append((_datetime_hoyer(match), name, info))
        elif release["kind"] == "aberystwyth_zip":
            match = ABER_PATTERN.fullmatch(name)
            if match:
                sequence_id = match.group("tray")
                sequences[sequence_id].append((_datetime_aber(match), name, info))
        elif release["kind"] == "inrae_zip":
            match = INRAE_PATTERN.fullmatch(name)
            if not match:
                continue
            trial = match.group("trial").upper()
            start = match.group("start")
            camera = match.group("camera").upper()
            if (start, camera) not in INRAE_ALLOWED.get(trial, set()):
                continue
            timestamp = _datetime_inrae(match)
            if not 9 <= timestamp.hour <= 19:
                continue
            sequence_id = f"{trial}:{start}:{camera}"
            sequences[sequence_id].append((timestamp, name, info))
        else:
            raise ValueError(f"unexpected ZIP kind: {release['kind']}")
    for frames in sequences.values():
        frames.sort(key=lambda item: (item[0], item[1]))
    return dict(sorted(sequences.items()))


def _tar_sequences(
    archive_path: Path,
) -> dict[str, list[tuple[datetime, str, int]]]:
    """Index Hoyer member names without extracting the compressed payload."""
    sequences: dict[str, list[tuple[datetime, str, int]]] = defaultdict(list)
    archive_members = []
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            if not member.isfile():
                continue
            match = HOYER_PATTERN.search(member.name)
            if not match:
                continue
            sequence_id = match.group("fov").lower()
            sequences[sequence_id].append(
                (_datetime_hoyer(match), member.name, member.size)
            )
            archive_members.append(member.name)
    if len(archive_members) != len(set(archive_members)):
        raise ValueError("Hoyer archive repeats an eligible member name")
    for frames in sequences.values():
        frames.sort(key=lambda item: (item[0], item[1]))
    ordered = dict(sorted(sequences.items()))
    return ordered


def _iter_tar_blocks(
    archive_path: Path,
    sequences: dict[str, list[tuple[datetime, str, int]]],
    extraction_root: Path,
) -> Iterable[
    tuple[str, int, list[tuple[datetime, str, int]], list[Path]]
]:
    """Yield one extracted 48-frame Hoyer block at a time."""
    planned: dict[str, tuple[tuple[str, int], int]] = {}
    blocks: dict[tuple[str, int], list[tuple[datetime, str, int]]] = {}
    for sequence_id, block_index, block in _blocks(sequences):
        key = (sequence_id, block_index)
        blocks[key] = block
        for slot, (_, member_name, _) in enumerate(block):
            if member_name in planned:
                raise ValueError("Hoyer block plan repeats an archive member")
            planned[member_name] = (key, slot)

    seen: set[str] = set()
    pending_paths: dict[tuple[str, int], list[Path | None]] = {}
    pending_roots: dict[tuple[str, int], Path] = {}
    with tarfile.open(archive_path, mode="r|gz") as archive:
        for member in archive:
            plan = planned.get(member.name)
            if plan is None:
                continue
            if not member.isfile() or member.name in seen:
                raise ValueError(f"invalid planned Hoyer member: {member.name}")
            key, slot = plan
            if key not in pending_paths:
                pending_paths[key] = [None] * FRAME_COUNT
                pending_roots[key] = (
                    extraction_root / _safe_name(key[0]) / f"block-{key[1]:04d}"
                )
                pending_roots[key].mkdir(parents=True, exist_ok=False)
            source = archive.extractfile(member)
            if source is None:
                raise ValueError(f"cannot extract archive member: {member.name}")
            suffix = PurePosixPath(member.name).suffix.lower()
            destination = pending_roots[key] / f"frame-{slot:03d}{suffix}"
            with source, destination.open("xb") as output:
                shutil.copyfileobj(source, output, length=1024 * 1024)
            pending_paths[key][slot] = destination
            seen.add(member.name)
            if all(path is not None for path in pending_paths[key]):
                completed_paths = [path for path in pending_paths[key] if path is not None]
                try:
                    yield (
                        key[0],
                        key[1],
                        blocks[key],
                        completed_paths,
                    )
                finally:
                    shutil.rmtree(pending_roots[key])
                del pending_paths[key]
                del pending_roots[key]
    if pending_paths:
        raise ValueError("Hoyer archive ended inside one or more planned blocks")
    missing = set(planned) - seen
    if missing:
        raise ValueError(f"Hoyer archive is missing {len(missing)} planned members")


def _blocks(
    sequences: dict[str, list[tuple[datetime, str, Any]]]
) -> Iterable[tuple[str, int, list[tuple[datetime, str, Any]]]]:
    for sequence_id, frames in sorted(sequences.items()):
        if len({timestamp for timestamp, _, _ in frames}) != len(frames):
            raise ValueError(f"duplicate timestamp in sequence {sequence_id}")
        for block_index, offset in enumerate(range(0, len(frames) - FRAME_COUNT + 1, FRAME_COUNT)):
            yield sequence_id, block_index, frames[offset : offset + FRAME_COUNT]


def _stage_lanes(frames: list[Any]) -> list[tuple[list[Any], list[Any]]]:
    """Transpose one fixed-camera series into early/later 24-frame lanes.

    The input must contain complete 48-frame source blocks that have already passed
    frame-level integrity checks. Exactly 48 chronological frames are reserved in
    the middle, so every Input ends before every Target begins. Every retained frame
    is assigned to exactly one side of exactly one sample.
    """
    if len(frames) % FRAME_COUNT:
        raise ValueError("stage-lane input must contain complete 48-frame blocks")
    block_count = len(frames) // FRAME_COUNT
    lane_count = block_count - 1
    if lane_count <= 0:
        return []
    early = frames[: lane_count * NUM_FRAMES]
    late = frames[-lane_count * NUM_FRAMES :]
    if len(frames) - len(early) - len(late) != FRAME_COUNT:
        raise ValueError("stage-lane construction must reserve exactly 48 chronological frames")
    lanes = []
    for lane_index in range(lane_count):
        input_frames = [early[lane_index + offset * lane_count] for offset in range(NUM_FRAMES)]
        target_frames = [late[lane_index + offset * lane_count] for offset in range(NUM_FRAMES)]
        lanes.append((input_frames, target_frames))
    return lanes


def _hoyer_space_requirements(
    sequences: dict[str, list[tuple[datetime, str, int]]],
) -> tuple[int, int]:
    planned_blocks = list(_blocks(sequences))
    block_bytes = [
        sum(member_bytes for _, _, member_bytes in block)
        for _, _, block in planned_blocks
    ]
    return sum(block_bytes), max(block_bytes, default=0)


def _extract_zip_block(
    archive: zipfile.ZipFile,
    block: list[tuple[datetime, str, zipfile.ZipInfo]],
    target: Path,
) -> list[Path]:
    paths = []
    for index, (_, _, info) in enumerate(block):
        suffix = PurePosixPath(info.filename).suffix.lower()
        path = target / f"frame-{index:03d}{suffix}"
        with archive.open(info) as source, path.open("xb") as output:
            shutil.copyfileobj(source, output, length=1024 * 1024)
        paths.append(path)
    return paths


def _accept_candidate(
    *,
    release: dict[str, Any],
    sequence_id: str,
    block_index: int,
    block: list[tuple[datetime, str, Any]],
    paths: list[Path],
    raw_root: Path,
    prompt_record: dict[str, Any],
    used_members: set[tuple[str, str]],
    used_hashes: set[str],
    used_pixels: set[str],
    input_phase: str = "early or ongoing source-recorded regime",
    prompt_summary: str | None = None,
    regime_facts: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    timestamps = [item[0] for item in block]
    if (timestamps[NUM_FRAMES - 1] - timestamps[0]).total_seconds() < MIN_SIDE_SPAN_SECONDS:
        return None, "Input time span below frozen minimum"
    if (timestamps[-1] - timestamps[NUM_FRAMES]).total_seconds() < MIN_SIDE_SPAN_SECONDS:
        return None, "Target time span below frozen minimum"
    if (timestamps[-1] - timestamps[0]).total_seconds() < MIN_FULL_SPAN_SECONDS:
        return None, "full time span below frozen minimum"

    try:
        input_quality, target_quality, sample_quality = compute_sample_quality(
            paths[:NUM_FRAMES], paths[NUM_FRAMES:]
        )
    except FrameDecodeError:
        return None, "frame decode failure"
    frame_quality = input_quality + target_quality
    reason = _quality_pass(frame_quality, sample_quality)
    if reason:
        return None, reason

    records = []
    candidate_members: set[tuple[str, str]] = set()
    candidate_hashes: set[str] = set()
    candidate_pixels: set[str] = set()
    for order, ((timestamp, member_name, _), path, quality) in enumerate(
        zip(block, paths, frame_quality, strict=True)
    ):
        file_record = _record_file(path, "")
        member_identity = (release["release_id"], member_name)
        if member_identity in candidate_members or member_identity in used_members:
            return None, "archive member reused"
        if file_record["sha256"] in candidate_hashes or file_record["sha256"] in used_hashes:
            return None, "byte-identical source frame reused"
        pixel_hash = quality["decoded_pixel_sha256"]
        if pixel_hash in candidate_pixels or pixel_hash in used_pixels:
            return None, "decoded-identical source frame reused"
        candidate_members.add(member_identity)
        candidate_hashes.add(file_record["sha256"])
        candidate_pixels.add(pixel_hash)
        suffix = path.suffix.lower()
        relative_key = (
            f"sources/{release['release_id']}/frames/{_safe_name(sequence_id)}/"
            f"{timestamp.strftime('%Y%m%dT%H%M%S')}-{order:02d}{suffix}"
        )
        destination = raw_root / relative_key
        _copy_exact(path, destination, file_record["sha256"])
        records.append(
            {
                "release_id": release["release_id"],
                "relative_key": relative_key,
                "archive_member": member_name,
                "bytes": file_record["bytes"],
                "sha256": file_record["sha256"],
                "capture_timestamp": timestamp.isoformat(),
                "capture_order": order,
                "sequence_id": sequence_id,
                "camera_region": f"{sequence_id}:full-frame",
                "width": file_record["width"],
                "height": file_record["height"],
                "quality": quality,
            }
        )

    used_members.update(candidate_members)
    used_hashes.update(candidate_hashes)
    used_pixels.update(candidate_pixels)
    source_id = (
        f"{release['release_id']}:{_safe_name(sequence_id)}:"
        f"block-{block_index:04d}:{timestamps[0].strftime('%Y%m%dT%H%M%S')}"
    )
    return {
        "index": -1,
        "source_priority": release["source_priority"],
        "source_block_index": block_index,
        "source_id": source_id,
        "release_id": release["release_id"],
        "dataset": release["dataset"],
        "crop": release["crop"],
        "split": _split(release["release_id"], sequence_id),
        "sequence_id": sequence_id,
        "camera_region": f"{sequence_id}:full-frame",
        "input_phase": input_phase,
        "license": release["license"],
        "regime": {
            "type": release["regime_type"],
            "prompt_summary": prompt_summary or release["prompt_summary"],
            "record": prompt_record,
            **(regime_facts or {}),
        },
        "quality": sample_quality,
        "input_frames": records[:NUM_FRAMES],
        "target_frames": records[NUM_FRAMES:],
    }, None


def _retained_horti(
    release: dict[str, Any],
    old_inventory_path: Path,
    raw_root: Path,
    used_members: set[tuple[str, str]],
    used_hashes: set[str],
    used_pixels: set[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    old = json.loads(old_inventory_path.read_text(encoding="utf-8"))
    base = release["raw_subprefix"].rstrip("/")
    archive = dict(old["archive_object"])
    archive["relative_key"] = f"{base}/{archive['relative_key']}"
    archive.pop("version_id", None)
    archive.pop("etag", None)
    release_record = {
        "release_id": release["release_id"],
        "dataset": release["dataset"],
        "official_url": release["official_url"],
        "doi": release["doi"],
        "license": release["license"],
        "archive": archive,
    }
    sources = []
    exclusions = []
    for old_source in old["sources"]:
        paths = [
            raw_root / base / frame["relative_key"]
            for frame in old_source["input_frames"] + old_source["target_frames"]
        ]
        if not all(path.is_file() for path in paths):
            raise FileNotFoundError("retained Horti Raw frames are incomplete below the base prefix")
        input_quality, target_quality, sample_quality = compute_sample_quality(
            paths[:NUM_FRAMES], paths[NUM_FRAMES:]
        )
        frame_quality = input_quality + target_quality
        reason = _quality_pass(frame_quality, sample_quality)
        if reason:
            exclusions.append({"source_id": old_source["source_id"], "reason": reason})
            continue
        records = []
        duplicate_reason = None
        for order, (frame, path, quality) in enumerate(
            zip(
                old_source["input_frames"] + old_source["target_frames"],
                paths,
                frame_quality,
                strict=True,
            )
        ):
            member_identity = (release["release_id"], frame["archive_member"])
            digest = _sha256(path)
            pixel_hash = quality["decoded_pixel_sha256"]
            if member_identity in used_members or digest in used_hashes or pixel_hash in used_pixels:
                duplicate_reason = "retained Horti frame collides with another selected frame"
                break
            probe = _probe_image(path)
            records.append(
                {
                    "release_id": release["release_id"],
                    "relative_key": f"{base}/{frame['relative_key']}",
                    "archive_member": frame["archive_member"],
                    "bytes": path.stat().st_size,
                    "sha256": digest,
                    "capture_timestamp": frame["capture_date"],
                    "capture_order": frame["capture_order"],
                    "sequence_id": old_source["sequence_id"],
                    "camera_region": f"{old_source['camera_zone']}:full-frame",
                    "width": probe["width"],
                    "height": probe["height"],
                    "quality": quality,
                }
            )
        if duplicate_reason:
            exclusions.append({"source_id": old_source["source_id"], "reason": duplicate_reason})
            continue
        for frame in records:
            used_members.add((release["release_id"], frame["archive_member"]))
            used_hashes.add(frame["sha256"])
            used_pixels.add(frame["quality"]["decoded_pixel_sha256"])
        old_record = old_source["intervention"]["record"]
        record = {
            "relative_key": f"{base}/{old_record['relative_key']}",
            "bytes": old_record["bytes"],
            "sha256": old_record["sha256"],
            "locator": old_record["locator"],
        }
        sources.append(
            {
                "index": -1,
                "source_priority": release["source_priority"],
                "source_block_index": 0,
                "source_id": old_source["source_id"],
                "release_id": release["release_id"],
                "dataset": release["dataset"],
                "crop": old_source["crop"],
                "split": old_source["split"],
                "sequence_id": old_source["sequence_id"],
                "camera_region": f"{old_source['camera_zone']}:full-frame",
                "input_phase": "pre-treatment",
                "license": release["license"],
                "regime": {
                    "type": "fertilization",
                    "prompt_summary": old_source["intervention"]["prompt_treatment_summary"],
                    "record": record,
                },
                "quality": sample_quality,
                "input_frames": records[:NUM_FRAMES],
                "target_frames": records[NUM_FRAMES:],
            }
        )
    return release_record, sources, exclusions


def _write_state(
    *,
    output: Path,
    selected: list[dict[str, Any]],
    exclusions: list[dict[str, Any]],
    source_releases: list[dict[str, Any]],
    catalog_record: Path,
    dataset_card: Path,
    historical_records: list[dict[str, Any]],
) -> None:
    for index, source in enumerate(selected):
        source["index"] = index
    ready = len(selected) == TARGET_SAMPLE_COUNT
    value = {
        "schema_version": PREINVENTORY_SCHEMA,
        "status": "ready_for_version_binding" if ready else "building",
        "task": {"id": TASK_ID, "name": TASK_NAME},
        "raw_prefix": RAW_PREFIX,
        "frame_policy": SOURCE_FRAME_POLICY,
        "expected_count": len(selected),
        "target_count": TARGET_SAMPLE_COUNT,
        "selected_raw_frame_count": len(selected) * FRAME_COUNT,
        "source_catalog": {
            "relative_key": CATALOG_RECORD_RELATIVE_KEY,
            "bytes": catalog_record.stat().st_size,
            "sha256": _sha256(catalog_record),
        },
        "dataset_card": {
            "relative_key": DATASET_CARD_RECORD_RELATIVE_KEY,
            "bytes": dataset_card.stat().st_size,
            "sha256": _sha256(dataset_card),
        },
        "historical_records": historical_records,
        "selection_policy": (
            "Retain eligible Horti samples, then process Hoyer, Aberystwyth, and INRAE releases "
            "in frozen priority/sequence/time order; partition each sequence once into "
            "non-overlapping 48-frame blocks, reject complete failing blocks without shifting, "
            "then add source-recorded Horti 2024 fertilizer-event blocks in camera-zone/event "
            "order, excluding each event date; assign output indices after exclusions."
        ),
        "exclusions": exclusions,
        "source_releases": source_releases,
        "sources": selected,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--dataset-card", type=Path, required=True)
    parser.add_argument("--horti-inventory", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--work-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-at-missing-archive", action="store_true")
    args = parser.parse_args()

    catalog = json.loads(args.catalog.read_text(encoding="utf-8"))
    if catalog.get("schema_version") != CATALOG_SCHEMA:
        raise ValueError("unexpected Task 37 source catalog schema")
    if catalog.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        raise ValueError("source catalog task identity mismatch")
    if catalog.get("target_sample_count") != TARGET_SAMPLE_COUNT:
        raise ValueError("source catalog target count mismatch")
    if catalog.get("frame_policy") != SOURCE_FRAME_POLICY:
        raise ValueError("source catalog frame policy mismatch")
    if not args.dataset_card.is_file():
        raise FileNotFoundError(args.dataset_card)
    releases = catalog.get("releases")
    if not isinstance(releases, list) or not releases:
        raise ValueError("source catalog releases are missing")
    if [release["source_priority"] for release in releases] != list(range(len(releases))):
        raise ValueError("source catalog priorities must be zero-based and contiguous")

    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.work_root.mkdir(parents=True, exist_ok=True)
    catalog_record = args.raw_root / CATALOG_RECORD_RELATIVE_KEY
    catalog_record.parent.mkdir(parents=True, exist_ok=True)
    if catalog_record.exists() and catalog_record.read_bytes() != args.catalog.read_bytes():
        raise ValueError("existing Raw source catalog differs")
    if not catalog_record.exists():
        shutil.copy2(args.catalog, catalog_record)
    dataset_card = args.raw_root / DATASET_CARD_RECORD_RELATIVE_KEY
    if dataset_card.exists() and dataset_card.read_bytes() != args.dataset_card.read_bytes():
        raise ValueError("existing Raw DATASET_CARD.md differs")
    if not dataset_card.exists():
        shutil.copy2(args.dataset_card, dataset_card)

    if args.resume and args.output.exists():
        prior = json.loads(args.output.read_text(encoding="utf-8"))
        if prior.get("schema_version") != PREINVENTORY_SCHEMA:
            raise ValueError("resume preinventory schema mismatch")
        prior_catalog_record = prior.get("source_catalog")
        prior_dataset_card = prior.get("dataset_card")
        for label, record in (
            ("source catalog", prior_catalog_record),
            ("dataset card", prior_dataset_card),
        ):
            if not isinstance(record, dict):
                raise ValueError(f"resume {label} record is missing")
            record_path = args.raw_root / record["relative_key"]
            if (
                not record_path.is_file()
                or record_path.stat().st_size != record["bytes"]
                or _sha256(record_path) != record["sha256"]
            ):
                raise ValueError(f"resume {label} local identity mismatch")
        historical_records = prior.get("historical_records", [])
        if not isinstance(historical_records, list):
            raise ValueError("resume historical records are invalid")
        for record in historical_records:
            if not isinstance(record, dict):
                raise ValueError("resume historical record must be an object")
            record_path = args.raw_root / record["relative_key"]
            if (
                not record_path.is_file()
                or record_path.stat().st_size != record["bytes"]
                or _sha256(record_path) != record["sha256"]
            ):
                raise ValueError("resume historical record local identity mismatch")
        current_catalog_sha256 = _sha256(catalog_record)
        if prior_catalog_record["sha256"] != current_catalog_sha256:
            old_catalog_path = args.raw_root / prior_catalog_record["relative_key"]
            old_catalog = json.loads(old_catalog_path.read_text(encoding="utf-8"))
            identity_fields = ("schema_version", "task", "target_sample_count", "frame_policy")
            if any(old_catalog.get(key) != catalog.get(key) for key in identity_fields):
                raise ValueError("resume source catalog task/frame identity drifted")
            old_releases = old_catalog.get("releases")
            if (
                not isinstance(old_releases, list)
                or catalog["releases"][: len(old_releases)] != old_releases
                or len(catalog["releases"]) <= len(old_releases)
            ):
                raise ValueError("resume source catalog is not an append-only extension")
            historical_by_key = {
                record["relative_key"]: record for record in historical_records
            }
            for record in (prior_catalog_record, prior_dataset_card):
                existing = historical_by_key.setdefault(record["relative_key"], record)
                if existing != record:
                    raise ValueError("resume historical record identity conflicts")
            historical_records = [
                historical_by_key[key] for key in sorted(historical_by_key)
            ]
        elif prior_catalog_record["relative_key"] != CATALOG_RECORD_RELATIVE_KEY:
            raise ValueError("resume source catalog path differs at matching identity")
        selected = prior.get("sources")
        exclusions = prior.get("exclusions")
        source_releases = prior.get("source_releases")
        if not all(isinstance(item, list) for item in (selected, exclusions, source_releases)):
            raise ValueError("resume preinventory collections are invalid")
    else:
        if args.output.exists():
            raise FileExistsError(f"refusing to overwrite {args.output} without --resume")
        selected = []
        exclusions = []
        source_releases = []
        historical_records = []
    used_members: set[tuple[str, str]] = set()
    used_hashes: set[str] = set()
    used_pixels: set[str] = set()
    for source in selected:
        for frame in source["input_frames"] + source["target_frames"]:
            member_identity = (frame["release_id"], frame["archive_member"])
            if member_identity in used_members:
                raise ValueError("resume state repeats an archive member")
            if frame["sha256"] in used_hashes:
                raise ValueError("resume state repeats a Raw SHA-256")
            pixel_hash = frame["quality"]["decoded_pixel_sha256"]
            if pixel_hash in used_pixels:
                raise ValueError("resume state repeats a decoded pixel SHA-256")
            used_members.add(member_identity)
            used_hashes.add(frame["sha256"])
            used_pixels.add(pixel_hash)
    processed_release_ids = {release["release_id"] for release in source_releases}

    for release in releases:
        if len(selected) >= TARGET_SAMPLE_COUNT:
            break
        if release["release_id"] in processed_release_ids:
            continue
        if release["kind"] == "retained_horti":
            release_record, retained, rejected = _retained_horti(
                release,
                args.horti_inventory,
                args.raw_root,
                used_members,
                used_hashes,
                used_pixels,
            )
            source_releases.append(release_record)
            selected.extend(retained)
            exclusions.extend(rejected)
            processed_release_ids.add(release["release_id"])
            _write_state(
                output=args.output,
                selected=selected,
                exclusions=exclusions,
                source_releases=source_releases,
                catalog_record=catalog_record,
                dataset_card=dataset_card,
                historical_records=historical_records,
            )
            continue

        try:
            archive_path, archive = _archive_record(release, args.raw_root)
        except FileNotFoundError:
            if args.stop_at_missing_archive:
                break
            raise
        prompt_record = _record_prompt_source(release, args.raw_root)
        source_releases.append(
            {
                "release_id": release["release_id"],
                "dataset": release["dataset"],
                "official_url": release["official_url"],
                "doi": release["doi"],
                "license": release["license"],
                "archive": archive,
            }
        )

        if release["kind"] == "hoyer_tar":
            with tempfile.TemporaryDirectory(prefix="task37-tar-", dir=args.work_root) as temp:
                sequences = _tar_sequences(archive_path)
                planned_bytes, largest_block_bytes = _hoyer_space_requirements(
                    sequences
                )
                free_bytes = shutil.disk_usage(args.raw_root).free
                reserve_bytes = 5 * 1024**3
                required_bytes = planned_bytes + largest_block_bytes + reserve_bytes
                if free_bytes < required_bytes:
                    raise ValueError(
                        "insufficient disk for bounded Hoyer extraction: "
                        f"free={free_bytes}, planned_frames={planned_bytes}, "
                        f"largest_block={largest_block_bytes}, "
                        f"reserve={reserve_bytes}"
                    )
                release_candidates = []
                for sequence_id, block_index, block, paths in _iter_tar_blocks(
                    archive_path, sequences, Path(temp)
                ):
                    source, reason = _accept_candidate(
                        release=release,
                        sequence_id=sequence_id,
                        block_index=block_index,
                        block=block,
                        paths=paths,
                        raw_root=args.raw_root,
                        prompt_record=prompt_record,
                        used_members=used_members,
                        used_hashes=used_hashes,
                        used_pixels=used_pixels,
                    )
                    if source is None:
                        if reason in {
                            "archive member reused",
                            "byte-identical source frame reused",
                            "decoded-identical source frame reused",
                        }:
                            raise ValueError(
                                f"Hoyer cross-block identity collision: {reason}"
                            )
                        exclusions.append(
                            {
                                "release_id": release["release_id"],
                                "sequence_id": sequence_id,
                                "source_block_index": block_index,
                                "reason": reason,
                            }
                        )
                    else:
                        release_candidates.append(source)
                release_candidates.sort(
                    key=lambda source: (
                        source["sequence_id"],
                        source["source_block_index"],
                        source["source_id"],
                    )
                )
                remaining = TARGET_SAMPLE_COUNT - len(selected)
                selected.extend(release_candidates[:remaining])
        elif release["kind"] == "horti_2024_zip":
            with zipfile.ZipFile(archive_path) as archive_file:
                sequences = _horti_2024_sequences(release, archive_file)
                release_candidates = []
                for sequence_id, block_index, event_date, block in _horti_2024_blocks(
                    release, sequences
                ):
                    with tempfile.TemporaryDirectory(
                        prefix="task37-horti-2024-block-", dir=args.work_root
                    ) as temp:
                        paths = _extract_zip_block(archive_file, block, Path(temp))
                        prompt_summary, regime_facts = _horti_2024_prompt_summary(
                            release, sequence_id, event_date
                        )
                        source, reason = _accept_candidate(
                            release=release,
                            sequence_id=sequence_id,
                            block_index=block_index,
                            block=block,
                            paths=paths,
                            raw_root=args.raw_root,
                            prompt_record=prompt_record,
                            used_members=used_members,
                            used_hashes=used_hashes,
                            used_pixels=used_pixels,
                            input_phase="pre-treatment",
                            prompt_summary=prompt_summary,
                            regime_facts=regime_facts,
                        )
                    if source is None:
                        exclusions.append(
                            {
                                "release_id": release["release_id"],
                                "sequence_id": sequence_id,
                                "source_block_index": block_index,
                                "event_date": event_date.isoformat(),
                                "reason": reason,
                            }
                        )
                    else:
                        release_candidates.append(source)
                release_candidates.sort(
                    key=lambda source: (
                        source["sequence_id"],
                        source["input_frames"][0]["capture_timestamp"],
                        source["source_block_index"],
                        source["source_id"],
                    )
                )
                remaining = TARGET_SAMPLE_COUNT - len(selected)
                selected.extend(release_candidates[:remaining])
        else:
            with zipfile.ZipFile(archive_path) as archive_file:
                bad_member = archive_file.testzip()
                if bad_member is not None:
                    raise ValueError(f"ZIP CRC failure at {bad_member}")
                sequences = _zip_sequences(release, archive_file)
                for sequence_id, block_index, block in _blocks(sequences):
                    with tempfile.TemporaryDirectory(
                        prefix="task37-zip-block-", dir=args.work_root
                    ) as temp:
                        paths = _extract_zip_block(archive_file, block, Path(temp))
                        source, reason = _accept_candidate(
                            release=release,
                            sequence_id=sequence_id,
                            block_index=block_index,
                            block=block,
                            paths=paths,
                            raw_root=args.raw_root,
                            prompt_record=prompt_record,
                            used_members=used_members,
                            used_hashes=used_hashes,
                            used_pixels=used_pixels,
                        )
                    if source is None:
                        exclusions.append(
                            {
                                "release_id": release["release_id"],
                                "sequence_id": sequence_id,
                                "source_block_index": block_index,
                                "reason": reason,
                            }
                        )
                    else:
                        selected.append(source)
                    if len(selected) >= TARGET_SAMPLE_COUNT:
                        break

        processed_release_ids.add(release["release_id"])
        _write_state(
            output=args.output,
            selected=selected,
            exclusions=exclusions,
            source_releases=source_releases,
            catalog_record=catalog_record,
            dataset_card=dataset_card,
            historical_records=historical_records,
        )

    if len(selected) != TARGET_SAMPLE_COUNT:
        if not args.stop_at_missing_archive:
            raise ValueError(
                f"strict candidate shortfall: selected {len(selected)} of {TARGET_SAMPLE_COUNT}"
            )
        _write_state(
            output=args.output,
            selected=selected,
            exclusions=exclusions,
            source_releases=source_releases,
            catalog_record=catalog_record,
            dataset_card=dataset_card,
            historical_records=historical_records,
        )
    print(
        json.dumps(
            {
                "schema": "task37-multisource-preparation/3",
                "status": "PASS" if len(selected) == TARGET_SAMPLE_COUNT else "BUILDING",
                "samples": len(selected),
                "source_frames": len(used_members),
                "releases_used": len(source_releases),
                "exclusions": len(exclusions),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
