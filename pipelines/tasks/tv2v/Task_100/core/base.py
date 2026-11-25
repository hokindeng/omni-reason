"""Canonical four-file and Metadata 1.2 helpers for formal TV2V generation."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import imageio.v2 as imageio
from botocore.exceptions import ClientError


REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
FULL_COMMIT = re.compile(r"^[0-9a-f]{40}$")
FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
TOP_LEVEL_ORDER = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    logical_identity = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata["optional"],
    }
    return hashlib.sha256(canonical_json(logical_identity).encode("utf-8")).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_keys(
    value: Any,
    keys: list[str],
    *,
    field: str,
    canonical_order: bool,
) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"metadata.{field} must be an object")
    if set(value) != set(keys):
        raise ValueError(f"metadata.{field} must contain exactly {', '.join(keys)}")
    if canonical_order and list(value) != keys:
        raise ValueError(
            f"metadata.{field} must use canonical order: {', '.join(keys)}"
        )
    return value


def validate_metadata(
    metadata: dict[str, Any],
    *,
    sample_id: str | None = None,
    expected_commit: str | None = None,
    canonical_order: bool = True,
) -> None:
    if not isinstance(metadata, dict):
        raise ValueError("metadata must be an object")
    if set(metadata) != set(TOP_LEVEL_ORDER):
        raise ValueError("metadata must contain the canonical shared fields")
    if canonical_order and list(metadata) != TOP_LEVEL_ORDER:
        raise ValueError("metadata must use canonical top-level order")
    if metadata["schema_version"] != "1.2":
        raise ValueError("formal generation requires Metadata 1.2")
    if sample_id is not None and metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must equal the sample directory")
    if not isinstance(metadata["sample_id"], str) or not metadata["sample_id"]:
        raise ValueError("metadata.sample_id must be a non-empty string")

    task = _require_keys(
        metadata["task"],
        ["id", "name", "modality"],
        field="task",
        canonical_order=canonical_order,
    )
    if task["modality"] != "v2v":
        raise ValueError("metadata.task.modality must equal v2v")
    if not all(isinstance(task[key], str) and task[key] for key in ("id", "name")):
        raise ValueError("metadata.task id/name must be non-empty strings")

    source = _require_keys(
        metadata["source"],
        ["dataset", "split", "sample_id", "uri"],
        field="source",
        canonical_order=canonical_order,
    )
    if not all(isinstance(value, str) and value for value in source.values()):
        raise ValueError("metadata.source fields must be non-empty strings")
    if not source["uri"].startswith(("s3://", "generator://")):
        raise ValueError("metadata.source.uri must use s3:// or generator://")

    media = _require_keys(
        metadata["media"],
        ["input", "target"],
        field="media",
        canonical_order=canonical_order,
    )
    media_keys = ["file", "width", "height", "fps", "num_frames"]
    for role in ("input", "target"):
        item = _require_keys(
            media[role],
            media_keys,
            field=f"media.{role}",
            canonical_order=canonical_order,
        )
        if item["file"] != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is not canonical")
        numeric = (
            item["width"],
            item["height"],
            item["num_frames"],
            float(item["fps"]),
        )
        if (
            not isinstance(item["width"], int)
            or not isinstance(item["height"], int)
            or not isinstance(item["num_frames"], int)
            or isinstance(item["fps"], bool)
            or not isinstance(item["fps"], (int, float))
            or min(numeric) <= 0
        ):
            raise ValueError(f"metadata.media.{role} values must be positive")

    pipeline = _require_keys(
        metadata["pipeline"],
        ["name", "version", "commit"],
        field="pipeline",
        canonical_order=canonical_order,
    )
    if not all(
        isinstance(pipeline[key], str) and pipeline[key]
        for key in ("name", "version")
    ):
        raise ValueError("metadata.pipeline name/version must be non-empty")
    commit = pipeline["commit"]
    if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
        raise ValueError(
            "metadata.pipeline.commit must be a full lowercase 40-character SHA"
        )
    if expected_commit is not None and commit != expected_commit:
        raise ValueError("metadata.pipeline.commit does not match expected generation commit")

    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    identity = _require_keys(
        metadata["identity"],
        ["sample_fingerprint"],
        field="identity",
        canonical_order=canonical_order,
    )
    fingerprint = identity["sample_fingerprint"]
    if not isinstance(fingerprint, str) or not FINGERPRINT.fullmatch(fingerprint):
        raise ValueError("sample_fingerprint must be lowercase SHA-256")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("sample_fingerprint does not match task/source/optional")


def assert_clean_worktree(repository_root: str | Path) -> None:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(Path(repository_root)),
            "status",
            "--porcelain=v1",
            "--untracked-files=all",
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if result.stdout:
        raise ValueError("formal Validation/Full generation requires a clean worktree")


def resolve_clean_commit(repository_root: str | Path) -> str:
    assert_clean_worktree(repository_root)
    result = subprocess.run(
        ["git", "-C", str(Path(repository_root)), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    commit = result.stdout.strip()
    if not FULL_COMMIT.fullmatch(commit):
        raise ValueError("git HEAD is not a full lowercase commit SHA")
    return commit


def video_metadata(path: str | Path) -> dict[str, int | float]:
    reader = imageio.get_reader(Path(path))
    try:
        meta = reader.get_meta_data()
        width, height = meta["size"]
        frame_count = reader.count_frames()
        fps = float(meta["fps"])
    finally:
        reader.close()
    return {
        "width": int(width),
        "height": int(height),
        "fps": round(fps, 6),
        "num_frames": int(frame_count),
    }


def validate_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str,
    expected_sample_id: str | None = None,
) -> dict[str, Any]:
    root = Path(sample_dir)
    if not root.is_dir():
        raise ValueError(f"sample directory does not exist: {root}")
    canonical_sample_id = expected_sample_id or root.name
    observed = {path.name for path in root.iterdir()}
    if observed != REQUIRED_FILES:
        raise ValueError(
            f"{root.name} must contain exactly {', '.join(sorted(REQUIRED_FILES))}"
        )
    for name in REQUIRED_FILES:
        if (root / name).stat().st_size <= 0:
            raise ValueError(f"{root.name}/{name} is empty")
    prompt = (root / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("prompt.txt must be non-empty UTF-8")
    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=canonical_sample_id,
        expected_commit=expected_commit,
    )
    input_media = video_metadata(root / "input_video.mp4")
    target_media = video_metadata(root / "target_video.mp4")
    for role, observed_media in (
        ("input", input_media),
        ("target", target_media),
    ):
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if declared[field] != observed_media[field]:
                raise ValueError(f"{role} {field} disagrees with metadata")
        if abs(float(declared["fps"]) - float(observed_media["fps"])) > 1e-3:
            raise ValueError(f"{role} fps disagrees with metadata")
    return {
        "sample_id": canonical_sample_id,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input": input_media,
        "target": target_media,
        "files": {
            name: {
                "bytes": (root / name).stat().st_size,
                "sha256": file_sha256(root / name),
            }
            for name in sorted(REQUIRED_FILES)
        },
    }


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def publish_sample(sample_dir: str | Path, destination_uri: str, *, s3_client) -> dict:
    """Upload without overwrite; exact existing objects are resume-safe."""
    root = Path(sample_dir)
    bucket, prefix = _split_s3_uri(destination_uri.rstrip("/"))
    uploaded: list[str] = []
    skipped: list[str] = []
    for name in sorted(REQUIRED_FILES):
        path = root / name
        key = f"{prefix}/{root.name}/{name}"
        digest = file_sha256(path)
        size = path.stat().st_size
        try:
            remote = s3_client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code not in {"404", "NoSuchKey", "NotFound"}:
                raise
        else:
            if (
                int(remote["ContentLength"]) == size
                and remote.get("Metadata", {}).get("sha256") == digest
            ):
                skipped.append(key)
                continue
            raise ValueError(f"refusing to overwrite non-identical S3 object: s3://{bucket}/{key}")
        with path.open("rb") as handle:
            s3_client.put_object(
                Bucket=bucket,
                Key=key,
                Body=handle,
                ContentLength=size,
                Metadata={"sha256": digest},
                IfNoneMatch="*",
            )
        uploaded.append(key)
    return {"uploaded": uploaded, "skipped": skipped}
