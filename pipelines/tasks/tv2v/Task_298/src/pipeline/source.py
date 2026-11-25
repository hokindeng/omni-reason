from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .config import (
    CAMERA_ROLES,
    MANIFEST_KEY,
    MANIFEST_SOURCE_PREFIX,
    RAW_BUCKET,
    RAW_PREFIX,
    TASK_ID,
    TASK_NAME,
)
from .models import Candidate
from .prompting import normalize_source_task


def load_manifest(s3: Any) -> dict[str, Any]:
    identity = object_identity(s3, MANIFEST_KEY)
    value = json.loads(s3.get_object(
        Bucket=RAW_BUCKET, Key=MANIFEST_KEY, VersionId=identity["version_id"]
    )["Body"].read())
    if not isinstance(value.get("manifest"), list):
        raise ValueError("raw_manifest_missing_records")
    value["_object_identity"] = identity
    return value


def object_identity(s3: Any, key: str) -> dict[str, Any]:
    head = s3.head_object(Bucket=RAW_BUCKET, Key=key)
    version_id = head.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("raw_object_has_no_version_id")
    return {
        "uri": f"s3://{RAW_BUCKET}/{key}",
        "version_id": version_id,
        "etag": head["ETag"].strip('"'),
        "bytes": int(head["ContentLength"]),
    }


def _episode_relative(record: dict[str, Any]) -> str:
    episode = record.get("episode")
    if not isinstance(episode, str) or not episode.startswith(MANIFEST_SOURCE_PREFIX):
        raise ValueError("unexpected_manifest_episode_uri")
    return episode[len(MANIFEST_SOURCE_PREFIX):].strip("/") + "/"


def resolve_candidate(s3: Any, manifest: dict[str, Any], ordinal: int) -> Candidate:
    if ordinal < 0:
        raise ValueError("candidate ordinal must be nonnegative")
    manifest_index, camera_index = divmod(ordinal, len(CAMERA_ROLES))
    records = manifest["manifest"]
    if manifest_index >= len(records):
        raise ValueError("candidate ordinal exceeds raw manifest")
    record = records[manifest_index]
    if record.get("files") != 5:
        raise ValueError("incomplete_manifest_episode")
    relative = _episode_relative(record)
    lab = relative.split("/", 1)[0]
    prefix = f"{RAW_PREFIX}{relative}"
    listed = s3.list_objects_v2(Bucket=RAW_BUCKET, Prefix=prefix).get("Contents", [])
    keys = {item["Key"] for item in listed}
    metadata_keys = sorted(key for key in keys if Path(key).name.startswith("metadata_")
                           and key.endswith(".json"))
    trajectory_key = f"{prefix}trajectory.h5"
    if len(metadata_keys) != 1 or trajectory_key not in keys:
        raise ValueError("episode_metadata_or_trajectory_missing")
    metadata_identity = object_identity(s3, metadata_keys[0])
    metadata = json.loads(s3.get_object(
        Bucket=RAW_BUCKET, Key=metadata_keys[0], VersionId=metadata_identity["version_id"]
    )["Body"].read())
    if metadata.get("success") is not True:
        raise ValueError("source_episode_not_successful")
    source_task = normalize_source_task(metadata.get("current_task", ""))
    camera_role = CAMERA_ROLES[camera_index]
    relative_video = metadata.get(f"{camera_role}_mp4_path")
    if not isinstance(relative_video, str) or not relative_video:
        raise ValueError("external_camera_path_missing")
    video_key = f"{RAW_PREFIX}{lab}/{relative_video.lstrip('/')}"
    if video_key not in keys:
        raise ValueError("metadata_declared_video_missing")
    source_uuid = metadata.get("uuid")
    if not isinstance(source_uuid, str) or not source_uuid:
        raise ValueError("source_uuid_missing")
    raw_objects = {
        "manifest": manifest["_object_identity"],
        "metadata": metadata_identity,
        "trajectory": object_identity(s3, trajectory_key),
        "video": object_identity(s3, video_key),
    }
    return Candidate(
        ordinal=ordinal,
        manifest_index=manifest_index,
        camera_role=camera_role,
        lab=lab,
        relative_episode_prefix=relative,
        metadata_key=metadata_keys[0],
        trajectory_key=trajectory_key,
        video_key=video_key,
        source_uuid=source_uuid,
        source_task=source_task,
        raw_objects=raw_objects,
    )


def sample_id(candidate: Candidate) -> str:
    return f"{TASK_ID}_{TASK_NAME}_{candidate.ordinal:09d}"


def cache_path(cache_root: Path, key: str, version_id: str) -> Path:
    suffix = Path(key).suffix
    identity = f"{key}\n{version_id}"
    return cache_root / f"{hashlib.sha256(identity.encode('utf-8')).hexdigest()}{suffix}"


def download_cached(s3: Any, key: str, version_id: str, cache_root: Path) -> Path:
    path = cache_path(cache_root, key, version_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temporary = path.with_suffix(path.suffix + ".part")
        s3.download_file(RAW_BUCKET, key, str(temporary), ExtraArgs={"VersionId": version_id})
        temporary.replace(path)
    return path
