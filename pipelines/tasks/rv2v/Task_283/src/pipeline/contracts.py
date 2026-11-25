"""Task 283 five-part media validation and additive publication."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlparse

import imageio.v2 as imageio

from core import validate_sample_directory

from . import config


ROOT_ENTRIES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    "reference",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = int(reader.count_frames())
    finally:
        reader.close()
    width, height = (int(value) for value in metadata["size"])
    return {
        "width": width,
        "height": height,
        "fps": float(metadata["fps"]),
        "num_frames": frame_count,
    }


def validate_sample(
    sample_dir: Path,
    *,
    expected_commit: str,
    expected_sample_id: str | None = None,
) -> dict:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory does not exist: {sample_dir}")
    sample_id = expected_sample_id or sample_dir.name
    if {path.name for path in sample_dir.iterdir()} != ROOT_ENTRIES:
        raise ValueError(f"{sample_id} must contain four core files and reference/")
    canonical = validate_sample_directory(sample_dir, expected_commit=expected_commit)
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if not prompt.strip():
        raise ValueError("prompt.txt must be non-empty UTF-8")

    media = {
        "input": video_metadata(sample_dir / "input_video.mp4"),
        "target": video_metadata(sample_dir / "target_video.mp4"),
        "reference": video_metadata(sample_dir / config.REFERENCE_PATH),
    }
    for role in ("input", "target"):
        declared = metadata["media"][role]
        for field in ("width", "height", "num_frames"):
            if media[role][field] != declared[field]:
                raise ValueError(f"{role} {field} disagrees with metadata")
        if abs(float(media[role]["fps"]) - float(declared["fps"])) > 1e-3:
            raise ValueError(f"{role} fps disagrees with metadata")
    reference_properties = metadata["reference"]["assets"][0]["properties"]
    for field in ("width", "height", "num_frames"):
        if media["reference"][field] != reference_properties[field]:
            raise ValueError(f"Reference {field} disagrees with metadata")
    if abs(float(media["reference"]["fps"]) - float(reference_properties["fps"])) > 1e-3:
        raise ValueError("Reference fps disagrees with metadata")
    if not (media["input"] == media["target"] == media["reference"]):
        raise ValueError("Task 283 Input, Reference, and Target media must align exactly")
    return {
        **canonical,
        "fingerprint": metadata["identity"]["sample_fingerprint"],
        "input": media["input"],
        "target": media["target"],
        "reference": media["reference"],
        "files": {
            path.relative_to(sample_dir).as_posix(): {
                "bytes": path.stat().st_size,
                "sha256": file_sha256(path),
            }
            for path in sorted(item for item in sample_dir.rglob("*") if item.is_file())
        },
    }


def _split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def publish_sample(sample_dir: Path, destination_uri: str, *, s3_client) -> dict:
    """Upload all five-part payload files conditionally and never overwrite."""
    from botocore.exceptions import ClientError

    bucket, prefix = _split_s3_uri(destination_uri.rstrip("/"))
    uploaded, skipped, pending = [], [], []
    files = sorted(item for item in sample_dir.rglob("*") if item.is_file())
    for path in files:
        relative = path.relative_to(sample_dir).as_posix()
        digest, size = file_sha256(path), path.stat().st_size
        key = f"{prefix}/{sample_dir.name}/{relative}"
        try:
            remote = s3_client.head_object(Bucket=bucket, Key=key)
        except ClientError as exc:
            if exc.response.get("Error", {}).get("Code") not in {
                "404",
                "NoSuchKey",
                "NotFound",
            }:
                raise
        else:
            if (
                int(remote["ContentLength"]) == size
                and remote.get("Metadata", {}).get("sha256") == digest
            ):
                skipped.append(key)
                continue
            raise ValueError(
                f"refusing to overwrite non-identical S3 object: s3://{bucket}/{key}"
            )
        pending.append((path, key, digest, size))
    for path, key, digest, size in pending:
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
