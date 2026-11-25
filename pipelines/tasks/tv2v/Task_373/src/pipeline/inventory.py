from __future__ import annotations

import gzip
import hashlib
import json
import re
import zipfile
from pathlib import Path
from typing import Any

from .config import (
    DIFFICULTY,
    ENVIRONMENT,
    EXPECTED_COMMON_FRAME_COUNT,
    EXPECTED_FRAME_COUNTS,
    EXPECTED_SAMPLE_COUNT,
    FRAME_COUNT,
    TARGET_CAMERA,
    TASK_ID,
    TASK_NAME,
    UPSTREAM_PINHOLE_CAMERAS,
    UPSTREAM_REPOSITORY,
    UPSTREAM_REVISION,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def write_inventory(path: Path, value: dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = _canonical_json_bytes(value) + b"\n"
    with path.open("wb") as raw:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as handle:
            handle.write(payload)
    return sha256_file(path)


def load_inventory(path: Path, expected_sha256: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"source inventory SHA-256 mismatch: {observed} != {expected_sha256}"
        )
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    schema = value.get("schema")
    if schema not in {"task373-source-inventory/1", "task373-source-inventory/2"}:
        raise ValueError("unexpected source inventory schema")
    if value.get("task_id") != TASK_ID or value.get("task_name") != TASK_NAME:
        raise ValueError("source inventory Task identity mismatch")
    upstream = value.get("upstream", {})
    if (
        upstream.get("repository") not in {UPSTREAM_REPOSITORY, "fixture"}
        or not isinstance(upstream.get("revision"), str)
    ):
        raise ValueError("source inventory upstream identity mismatch")
    if schema == "task373-source-inventory/2":
        if upstream.get("revision") != UPSTREAM_REVISION:
            raise ValueError("full source inventory revision mismatch")
        if value.get("window") != {"frame_count": FRAME_COUNT, "stride": 1}:
            raise ValueError("full source inventory window contract mismatch")
        pairs = value.get("archive_pairs")
        if not isinstance(pairs, list) or value.get("archive_pair_count") != len(pairs):
            raise ValueError("full source inventory archive-pair count mismatch")
        ordinal = 0
        for pair_index, pair in enumerate(pairs):
            if pair.get("pair_index") != pair_index or pair.get("ordinal_start") != ordinal:
                raise ValueError("full source inventory pair ordering mismatch")
            if pair.get("difficulty") not in {"Data_easy", "Data_hard"}:
                raise ValueError("full source inventory difficulty mismatch")
            for camera in ("front", "fish"):
                archive = pair.get(camera)
                if (
                    not isinstance(archive, dict)
                    or not isinstance(archive.get("path"), str)
                    or not isinstance(archive.get("size"), int)
                    or archive["size"] <= 0
                    or not re.fullmatch(r"[0-9a-f]{64}", archive.get("sha256", ""))
                ):
                    raise ValueError(f"invalid full source {camera} archive identity")
            trajectories = pair.get("trajectories")
            if not isinstance(trajectories, list):
                raise ValueError("full source inventory trajectories missing")
            for trajectory in trajectories:
                frame_count = trajectory.get("frame_count")
                sample_count = trajectory.get("sample_count")
                if (
                    not re.fullmatch(r"P\d+", trajectory.get("trajectory", ""))
                    or not isinstance(frame_count, int)
                    or frame_count <= 0
                    or sample_count != max(0, frame_count - FRAME_COUNT + 1)
                    or trajectory.get("ordinal_start") != ordinal
                ):
                    raise ValueError("full source trajectory census mismatch")
                ordinal += sample_count
        if value.get("candidate_count") != ordinal:
            raise ValueError("full source inventory candidate count mismatch")
        return value

    archives = value.get("archives")
    if not isinstance(archives, dict) or set(archives) != set(UPSTREAM_PINHOLE_CAMERAS) | {
        TARGET_CAMERA
    }:
        raise ValueError("source inventory archive camera set mismatch")
    for camera, row in archives.items():
        if not isinstance(row.get("filename"), str) or not row["filename"]:
            raise ValueError(f"source inventory archive filename missing for {camera}")
        if not isinstance(row.get("version_id"), str) or not row["version_id"]:
            raise ValueError(f"source inventory archive VersionId missing for {camera}")
    samples = value.get("samples")
    if not isinstance(samples, list) or len(samples) != EXPECTED_SAMPLE_COUNT:
        raise ValueError("source inventory must contain exactly 14 samples")
    if [row.get("ordinal") for row in samples] != list(range(EXPECTED_SAMPLE_COUNT)):
        raise ValueError("source inventory ordinals are not continuous")
    for row in samples:
        frames = row.get("frames")
        if not isinstance(frames, list) or len(frames) != FRAME_COUNT:
            raise ValueError("each source inventory sample must contain 32 frames")
        expected_ids = list(range(row["start_frame"], row["end_frame"] + 1))
        if [frame.get("frame_id") for frame in frames] != expected_ids:
            raise ValueError("source inventory frame IDs are not contiguous")
        for frame in frames:
            if set(frame.get("sources", {})) != set(UPSTREAM_PINHOLE_CAMERAS) | {
                TARGET_CAMERA
            }:
                raise ValueError("source inventory frame has an invalid camera set")
    return value


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _validate_manifests(
    upstream_path: Path, raw_path: Path, archive_root: Path
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], str]:
    upstream = _load_json(upstream_path)
    if (
        upstream.get("schema") != "task373-upstream-archives/1"
        or upstream.get("repository") != UPSTREAM_REPOSITORY
        or upstream.get("revision") != UPSTREAM_REVISION
    ):
        raise ValueError("upstream archive manifest identity mismatch")
    objects = upstream.get("objects")
    if not isinstance(objects, list) or len(objects) != 7:
        raise ValueError("upstream archive manifest must contain seven objects")
    if {row.get("camera") for row in objects} != set(UPSTREAM_PINHOLE_CAMERAS) | {
        TARGET_CAMERA
    }:
        raise ValueError("upstream archive manifest camera set mismatch")

    raw = _load_json(raw_path)
    if raw.get("schema") != "tv2v-raw-manifest/1":
        raise ValueError("unexpected Raw manifest schema")
    if raw.get("task_id") != TASK_ID or raw.get("task_name") != TASK_NAME:
        raise ValueError("Raw manifest Task identity mismatch")
    raw_objects = raw.get("objects")
    if not isinstance(raw_objects, list) or len(raw_objects) != 7:
        raise ValueError("Raw manifest must contain exactly seven archive objects")
    raw_by_filename = {row.get("filename"): row for row in raw_objects}
    if len(raw_by_filename) != 7:
        raise ValueError("Raw manifest filenames must be unique")

    raw_manifest_sha256 = sha256_file(raw_path)
    checked: dict[str, dict[str, Any]] = {}
    for expected in objects:
        filename = expected["filename"]
        local = archive_root / filename
        if not local.is_file() or local.stat().st_size != expected["size"]:
            raise ValueError(f"missing or size-drifted archive: {filename}")
        observed_sha256 = sha256_file(local)
        if observed_sha256 != expected["sha256"]:
            raise ValueError(f"SHA-drifted archive: {filename}")
        raw_row = raw_by_filename.get(filename)
        if raw_row is None:
            raise ValueError(f"Raw manifest is missing {filename}")
        for key in ("size", "sha256"):
            if raw_row.get(key) != expected[key]:
                raise ValueError(f"Raw manifest {key} mismatch for {filename}")
        if not isinstance(raw_row.get("key"), str) or not raw_row["key"]:
            raise ValueError(f"Raw manifest key missing for {filename}")
        if not isinstance(raw_row.get("version_id"), str) or not raw_row["version_id"]:
            raise ValueError(f"Raw manifest VersionId missing for {filename}")
        checked[expected["camera"]] = {
            **expected,
            "s3_key": raw_row["key"],
            "version_id": raw_row["version_id"],
        }
    return objects, checked, raw_manifest_sha256


def _member_pattern(camera: str) -> re.Pattern[str]:
    suffix = (
        r"_lcam_fish_image\.png" if camera == TARGET_CAMERA
        else rf"_lcam_{re.escape(camera)}\.png"
    )
    folder = "image_lcam_fish" if camera == TARGET_CAMERA else f"image_lcam_{camera}"
    return re.compile(
        rf"^{re.escape(ENVIRONMENT)}/{re.escape(DIFFICULTY)}/"
        rf"(P\d{{3}})/{folder}/(\d{{6}}){suffix}$"
    )


def _index_archive(
    archive: zipfile.ZipFile, camera: str
) -> dict[tuple[str, int], zipfile.ZipInfo]:
    pattern = _member_pattern(camera)
    result: dict[tuple[str, int], zipfile.ZipInfo] = {}
    for info in archive.infolist():
        match = pattern.fullmatch(info.filename)
        if not match:
            continue
        key = (match.group(1), int(match.group(2)))
        if key in result:
            raise ValueError(f"duplicate {camera} member for {key}")
        result[key] = info
    if len(result) != EXPECTED_COMMON_FRAME_COUNT:
        raise ValueError(f"{camera} archive must contain exactly 500 RGB frames")
    return result


def build_inventory(
    upstream_path: Path,
    raw_manifest_path: Path,
    archive_root: Path,
) -> dict[str, Any]:
    _, archive_rows, raw_manifest_sha256 = _validate_manifests(
        upstream_path, raw_manifest_path, archive_root
    )
    cameras = (*UPSTREAM_PINHOLE_CAMERAS, TARGET_CAMERA)
    archives = {
        camera: zipfile.ZipFile(archive_root / archive_rows[camera]["filename"])
        for camera in cameras
    }
    try:
        indices = {
            camera: _index_archive(archives[camera], camera) for camera in cameras
        }
        common = set.intersection(*(set(indices[camera]) for camera in cameras))
        if len(common) != EXPECTED_COMMON_FRAME_COUNT:
            raise ValueError("seven-view common frame set must contain exactly 500 frames")
        for camera in cameras:
            if set(indices[camera]) != common:
                raise ValueError(f"{camera} frame set differs from the common frame set")

        by_trajectory: dict[str, list[int]] = {}
        for trajectory, frame_id in sorted(common):
            by_trajectory.setdefault(trajectory, []).append(frame_id)
        if {key: len(value) for key, value in by_trajectory.items()} != EXPECTED_FRAME_COUNTS:
            raise ValueError("trajectory frame census mismatch")
        for trajectory, frame_ids in by_trajectory.items():
            if frame_ids != list(range(len(frame_ids))):
                raise ValueError(f"{trajectory} frame IDs are not zero-based contiguous")

        samples: list[dict[str, Any]] = []
        for trajectory, frame_ids in sorted(by_trajectory.items()):
            starts = [0, len(frame_ids) - FRAME_COUNT]
            if starts[1] < FRAME_COUNT:
                raise ValueError(f"{trajectory} windows unexpectedly overlap")
            for window_index, start in enumerate(starts):
                frame_records = []
                for frame_id in range(start, start + FRAME_COUNT):
                    sources: dict[str, dict[str, Any]] = {}
                    for camera in cameras:
                        info = indices[camera][(trajectory, frame_id)]
                        payload = archives[camera].read(info)
                        sources[camera] = {
                            "archive": archive_rows[camera]["filename"],
                            "member": info.filename,
                            "bytes": info.file_size,
                            "crc32": f"{info.CRC:08x}",
                            "sha256": hashlib.sha256(payload).hexdigest(),
                        }
                    frame_records.append({"frame_id": frame_id, "sources": sources})
                samples.append(
                    {
                        "ordinal": len(samples),
                        "trajectory": trajectory,
                        "window_index": window_index,
                        "start_frame": start,
                        "end_frame": start + FRAME_COUNT - 1,
                        "frames": frame_records,
                    }
                )
        if len(samples) != EXPECTED_SAMPLE_COUNT:
            raise ValueError("candidate sample count mismatch")
        return {
            "schema": "task373-source-inventory/1",
            "task_id": TASK_ID,
            "task_name": TASK_NAME,
            "upstream": {
                "repository": UPSTREAM_REPOSITORY,
                "revision": UPSTREAM_REVISION,
                "environment": ENVIRONMENT,
                "difficulty": DIFFICULTY,
            },
            "raw_manifest_sha256": raw_manifest_sha256,
            "archives": {camera: archive_rows[camera] for camera in sorted(cameras)},
            "samples": samples,
        }
    finally:
        for archive in archives.values():
            archive.close()
