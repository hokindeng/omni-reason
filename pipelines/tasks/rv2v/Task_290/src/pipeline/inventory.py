from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tarfile
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Iterable

from .camera import parse_extrinsic, relative_camera_poses
from .config import (
    ALL_CAMERAS,
    ARCHIVE_ROOT,
    EXPECTED_SCENES,
    FRAME_COUNT,
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_KEY,
    RAW_ARCHIVE_SHA256,
    RAW_ARCHIVE_VERSION_ID,
    SOURCE_CAMERA,
    TARGET_CAMERAS,
)


SCENE = re.compile(r"^scene([1-9]\d*)$")
VIDEO_MEMBER = re.compile(
    rf"^{re.escape(ARCHIVE_ROOT)}/(scene[1-9]\d*)/videos/(cam\d{{2}})\.mp4$"
)
CAMERA_MEMBER = re.compile(
    rf"^{re.escape(ARCHIVE_ROOT)}/(scene[1-9]\d*)/cameras/camera_extrinsics\.json$"
)
SHA256 = re.compile(r"^[0-9a-f]{64}$")
INVENTORY_SCHEMA = "task290.syncam-source-inventory.v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _sha256_stream(handle: BinaryIO) -> str:
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
        digest.update(block)
    return digest.hexdigest()


def _scene_number(scene_id: str) -> int:
    match = SCENE.fullmatch(scene_id)
    if not match:
        raise ValueError(f"invalid scene identity: {scene_id}")
    return int(match.group(1))


def _parse_camera_metadata(payload: bytes, scene_id: str) -> dict[str, Any]:
    try:
        metadata = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid camera metadata JSON: {scene_id}") from exc
    expected_frames = {f"frame{index}" for index in range(FRAME_COUNT)}
    if not isinstance(metadata, dict) or set(metadata) != expected_frames:
        raise ValueError(f"camera metadata frame set mismatch: {scene_id}")
    frame_zero = metadata["frame0"]
    if not isinstance(frame_zero, dict) or set(frame_zero) != set(ALL_CAMERAS):
        raise ValueError(f"camera metadata camera set mismatch: {scene_id}")
    if any(metadata[f"frame{index}"] != frame_zero for index in range(1, FRAME_COUNT)):
        raise ValueError(f"SynCam cameras must be stationary: {scene_id}")
    extrinsics = {
        camera: parse_extrinsic(frame_zero[camera]) for camera in ALL_CAMERAS
    }
    return {
        "extrinsics": extrinsics,
        "relative_camera_poses": relative_camera_poses(extrinsics, SOURCE_CAMERA),
    }


def _atomic_write(path: Path, payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    if path.exists():
        if sha256_file(path) != digest:
            raise FileExistsError(f"refusing to overwrite different inventory output: {path}")
        return "skipped"
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.rename(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return "written"


def build_source_inventory(
    archive: Path,
    output: Path,
    *,
    expected_archive_bytes: int = RAW_ARCHIVE_BYTES,
    expected_archive_sha256: str = RAW_ARCHIVE_SHA256,
    expected_scenes: int = EXPECTED_SCENES,
) -> dict[str, Any]:
    if expected_archive_bytes <= 0 or expected_scenes <= 0:
        raise ValueError("expected archive bytes and scene count must be positive")
    if not SHA256.fullmatch(expected_archive_sha256):
        raise ValueError("expected archive SHA-256 is invalid")
    observed_bytes = archive.stat().st_size
    if observed_bytes != expected_archive_bytes:
        raise ValueError(
            "archive byte count mismatch: "
            f"expected {expected_archive_bytes}, observed {observed_bytes}"
        )
    observed_archive_sha256 = sha256_file(archive)
    if observed_archive_sha256 != expected_archive_sha256:
        raise ValueError("archive SHA-256 mismatch")

    scenes: dict[str, dict[str, Any]] = {}
    with tarfile.open(archive, mode="r|gz") as source:
        for member in source:
            if not member.isfile():
                continue
            video_match = VIDEO_MEMBER.fullmatch(member.name)
            if video_match:
                scene_id, camera = video_match.groups()
                if camera not in ALL_CAMERAS:
                    raise ValueError(f"unexpected train camera: {member.name}")
                record = scenes.setdefault(scene_id, {"videos": {}})
                if camera in record["videos"]:
                    raise ValueError(f"duplicate video member: {member.name}")
                handle = source.extractfile(member)
                if handle is None:
                    raise ValueError(f"unreadable video member: {member.name}")
                record["videos"][camera] = {
                    "bytes": member.size,
                    "member": member.name,
                    "sha256": _sha256_stream(handle),
                }
                continue
            camera_match = CAMERA_MEMBER.fullmatch(member.name)
            if camera_match:
                scene_id = camera_match.group(1)
                record = scenes.setdefault(scene_id, {"videos": {}})
                if "camera_metadata" in record:
                    raise ValueError(f"duplicate camera metadata member: {member.name}")
                handle = source.extractfile(member)
                if handle is None:
                    raise ValueError(f"unreadable camera metadata member: {member.name}")
                payload = handle.read()
                parsed = _parse_camera_metadata(payload, scene_id)
                record["camera_metadata"] = {
                    "bytes": member.size,
                    "member": member.name,
                    "sha256": hashlib.sha256(payload).hexdigest(),
                }
                record.update(parsed)

    if len(scenes) != expected_scenes:
        raise ValueError(
            f"scene count mismatch: expected {expected_scenes}, observed {len(scenes)}"
        )
    rows: list[dict[str, Any]] = []
    for scene_id in sorted(scenes, key=_scene_number):
        record = scenes[scene_id]
        if set(record["videos"]) != set(ALL_CAMERAS):
            raise ValueError(f"video camera set mismatch: {scene_id}")
        if "camera_metadata" not in record:
            raise ValueError(f"missing camera metadata: {scene_id}")
        if any(record["videos"][camera]["bytes"] <= 0 for camera in ALL_CAMERAS):
            raise ValueError(f"empty video member: {scene_id}")
        video_hashes = [record["videos"][camera]["sha256"] for camera in ALL_CAMERAS]
        if len(set(video_hashes)) != len(ALL_CAMERAS):
            raise ValueError(f"duplicate synchronized camera video bytes: {scene_id}")
        pose_keys = {
            json.dumps(record["relative_camera_poses"][camera], separators=(",", ":"))
            for camera in ALL_CAMERAS
        }
        if len(pose_keys) != len(ALL_CAMERAS):
            raise ValueError(f"duplicate relative camera pose: {scene_id}")
        rows.append(
            {
                "schema": INVENTORY_SCHEMA,
                "scene_id": scene_id,
                "split": "train",
                "camera_metadata": record["camera_metadata"],
                "cameras": {
                    camera: {
                        **record["videos"][camera],
                        "extrinsic": record["extrinsics"][camera],
                        "relative_camera_pose": record["relative_camera_poses"][camera],
                    }
                    for camera in ALL_CAMERAS
                },
            }
        )
    inventory_payload = b"".join(
        (
            json.dumps(
                row, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            )
            + "\n"
        ).encode("utf-8")
        for row in rows
    )
    inventory_sha256 = hashlib.sha256(inventory_payload).hexdigest()
    summary = {
        "schema": "task290.syncam-source-inventory-summary.v1",
        "archive": {
            "bytes": observed_bytes,
            "key": RAW_ARCHIVE_KEY,
            "sha256": observed_archive_sha256,
            "version_id": RAW_ARCHIVE_VERSION_ID,
        },
        "candidate_count": len(rows) * len(TARGET_CAMERAS),
        "inventory_sha256": inventory_sha256,
        "scene_count": len(rows),
        "source_camera": SOURCE_CAMERA,
        "target_cameras": list(TARGET_CAMERAS),
    }
    statuses = {
        "inventory": _atomic_write(output, inventory_payload),
        "sha256": _atomic_write(
            output.with_suffix(output.suffix + ".sha256"),
            (inventory_sha256 + "\n").encode("ascii"),
        ),
        "summary": _atomic_write(
            output.with_suffix(output.suffix + ".summary.json"),
            (json.dumps(summary, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        ),
    }
    return {**summary, "write_status": statuses}


def load_inventory(path: Path, expected_sha256: str) -> list[dict[str, Any]]:
    if not SHA256.fullmatch(expected_sha256):
        raise ValueError("source inventory SHA-256 is invalid")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ValueError("source inventory SHA-256 mismatch")
    rows = [json.loads(line) for line in payload.splitlines() if line]
    if not rows:
        raise ValueError("source inventory is empty")
    observed_scenes: set[str] = set()
    previous_scene = -1
    for row in rows:
        if row.get("schema") != INVENTORY_SCHEMA or row.get("split") != "train":
            raise ValueError("source inventory schema or split mismatch")
        scene_id = row.get("scene_id")
        number = _scene_number(scene_id)
        if number <= previous_scene or scene_id in observed_scenes:
            raise ValueError("source inventory scene order/identity mismatch")
        previous_scene = number
        observed_scenes.add(scene_id)
        if set(row.get("cameras", {})) != set(ALL_CAMERAS):
            raise ValueError(f"inventory camera set mismatch: {scene_id}")
        for camera in ALL_CAMERAS:
            camera_record = row["cameras"][camera]
            video_match = VIDEO_MEMBER.fullmatch(camera_record.get("member", ""))
            if (
                not isinstance(camera_record.get("bytes"), int)
                or camera_record["bytes"] <= 0
                or not SHA256.fullmatch(camera_record.get("sha256", ""))
                or video_match is None
                or video_match.groups() != (scene_id, camera)
                or not _valid_matrix(camera_record.get("extrinsic"))
                or not _valid_matrix(camera_record.get("relative_camera_pose"))
            ):
                raise ValueError(f"invalid inventory video record: {scene_id}/{camera}")
        camera_metadata = row.get("camera_metadata", {})
        metadata_match = CAMERA_MEMBER.fullmatch(camera_metadata.get("member", ""))
        if (
            not isinstance(camera_metadata.get("bytes"), int)
            or camera_metadata["bytes"] <= 0
            or not SHA256.fullmatch(camera_metadata.get("sha256", ""))
            or metadata_match is None
            or metadata_match.group(1) != scene_id
        ):
            raise ValueError(f"invalid inventory camera metadata: {scene_id}")
    return rows


def _valid_matrix(value: Any) -> bool:
    return (
        isinstance(value, list)
        and len(value) == 4
        and all(
            isinstance(row, list)
            and len(row) == 4
            and all(
                isinstance(item, (int, float))
                and not isinstance(item, bool)
                and math.isfinite(float(item))
                for item in row
            )
            for row in value
        )
    )


def expand_candidates(rows: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates = []
    for row in rows:
        for target_camera in TARGET_CAMERAS:
            candidates.append(
                {
                    "scene_id": row["scene_id"],
                    "split": row["split"],
                    "camera_metadata": row["camera_metadata"],
                    "input": row["cameras"][SOURCE_CAMERA],
                    "target": row["cameras"][target_camera],
                    "target_camera": target_camera,
                }
            )
    return candidates
