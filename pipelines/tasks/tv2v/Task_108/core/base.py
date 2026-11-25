"""Canonical four-file TV2V sample contract."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import cv2

REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
REQUIRED_METADATA = {
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
}
CANONICAL_METADATA_KEYS = [
    "schema_version",
    "sample_id",
    "task",
    "source",
    "media",
    "pipeline",
    "optional",
    "identity",
]
PUBLISH_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def video_metadata(path: Path) -> dict[str, int | float]:
    """Read intrinsic properties for one video without comparing it to another."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {path}")
    result = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(result["width"], result["height"], result["num_frames"]) <= 0:
        raise ValueError(f"Invalid video stream: {path}")
    return result


def video_encoding(path: Path) -> dict[str, str]:
    """Read the encoded codec and pixel format using ffmpeg diagnostics."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        try:
            import imageio_ffmpeg
        except ImportError as exc:
            raise RuntimeError("ffmpeg or imageio-ffmpeg is required to inspect video encoding") from exc
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    result = subprocess.run(
        [ffmpeg, "-hide_banner", "-i", str(path)],
        text=True,
        capture_output=True,
        check=False,
    )
    match = re.search(r"Video:\s*([A-Za-z0-9_]+).*?,\s*([A-Za-z0-9_]+)", result.stderr)
    if not match:
        raise ValueError(f"Could not read video codec/pixel format: {path}")
    return {"codec": match.group(1), "pixel_format": match.group(2)}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_metadata(
    metadata: dict[str, Any],
    sample_id: str,
    *,
    expected_commit: str | None = None,
) -> None:
    missing = REQUIRED_METADATA - metadata.keys()
    if missing:
        raise ValueError(f"Missing metadata fields: {sorted(missing)}")
    if list(metadata) != CANONICAL_METADATA_KEYS:
        raise ValueError(f"metadata keys must use canonical order: {CANONICAL_METADATA_KEYS}")
    if metadata["schema_version"] != "1.2":
        raise ValueError("metadata.schema_version must be '1.2'")
    if metadata["sample_id"] != sample_id:
        raise ValueError("metadata.sample_id must match the sample directory")
    task = metadata["task"]
    if not isinstance(task, dict):
        raise ValueError("metadata.task must be an object")
    if list(task) != ["id", "name", "modality"]:
        raise ValueError("metadata.task keys must be ordered as id, name, modality")
    for key in ("id", "name", "modality"):
        if not task.get(key):
            raise ValueError(f"metadata.task.{key} is required")
    if task.get("modality") != "v2v":
        raise ValueError("metadata.task.modality must be 'v2v'")
    expected_prefix = f"{task['id']}_{task['name']}_"
    suffix = sample_id.removeprefix(expected_prefix)
    if not sample_id.startswith(expected_prefix) or len(suffix) != 9 or not suffix.isdigit():
        raise ValueError("sample_id must follow <ID>_<task_name>_NNNNNNNNN")
    source = metadata["source"]
    if not isinstance(source, dict):
        raise ValueError("metadata.source must be an object")
    if list(source) != ["dataset", "split", "sample_id", "uri"]:
        raise ValueError("metadata.source keys must be ordered as dataset, split, sample_id, uri")
    for key in ("dataset", "split", "sample_id", "uri"):
        if not source.get(key):
            raise ValueError(f"metadata.source.{key} is required")
    if not isinstance(metadata["optional"], dict):
        raise ValueError("metadata.optional must be an object")
    if list(metadata["media"]) != ["input", "target"]:
        raise ValueError("metadata.media keys must be ordered as input, target")
    for role in ("input", "target"):
        media = metadata["media"].get(role, {})
        if list(media) != ["file", "width", "height", "fps", "num_frames"]:
            raise ValueError(
                f"metadata.media.{role} keys must be ordered as file, width, height, fps, num_frames"
            )
        if media.get("file") != f"{role}_video.mp4":
            raise ValueError(f"metadata.media.{role}.file is invalid")
        for key in ("width", "height", "fps", "num_frames"):
            if not media.get(key):
                raise ValueError(f"metadata.media.{role}.{key} is required")
    if list(metadata["pipeline"]) != ["name", "version", "commit"]:
        raise ValueError(
            "metadata.pipeline keys must be ordered as name, version, commit"
        )
    for key in ("name", "version", "commit"):
        if not metadata["pipeline"].get(key):
            raise ValueError(f"metadata.pipeline.{key} is required")
    commit = metadata["pipeline"]["commit"]
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError(
            "metadata.pipeline.commit must be a full lowercase Git SHA"
        )
    if expected_commit is not None and commit != expected_commit:
        raise ValueError(
            "metadata.pipeline.commit does not match the producing commit"
        )
    identity = metadata["identity"]
    if not isinstance(identity, dict):
        raise ValueError("metadata.identity must be an object")
    if list(identity) != ["sample_fingerprint"]:
        raise ValueError("metadata.identity must contain only sample_fingerprint")
    fingerprint = identity.get("sample_fingerprint", "")
    if not isinstance(fingerprint, str) or not re.fullmatch(r"[0-9a-f]{64}", fingerprint):
        raise ValueError("metadata.identity.sample_fingerprint must be a SHA-256 hex digest")
    if fingerprint != compute_sample_fingerprint(metadata):
        raise ValueError("metadata.identity.sample_fingerprint does not match sample identity")


def compute_sample_fingerprint(metadata: dict[str, Any]) -> str:
    """Hash stable logical sample identity using task, source, and optional facts."""
    identity_input = {
        "task": metadata["task"],
        "source": metadata["source"],
        "optional": metadata.get("optional", {}),
    }
    canonical = json.dumps(identity_input, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_sample(sample: TaskSample, output_root: Path) -> Path:
    """Write and validate one sample in staging before an atomic directory rename."""
    destination = Path(output_root) / sample.sample_id
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Sample destination already exists: {destination}")
    staging_root = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root))
    staging = staging_root / sample.sample_id
    staging.mkdir()
    try:
        for source, filename in (
            (sample.input_video, "input_video.mp4"),
            (sample.target_video, "target_video.mp4"),
        ):
            shutil.copy2(source, staging / filename)
        (staging / "prompt.txt").write_text(sample.prompt.strip() + "\n", encoding="utf-8")
        (staging / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(staging)
        staging.rename(destination)
        staging_root.rmdir()
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return destination


def validate_sample(
    sample_dir: Path,
    *,
    expected_commit: str | None = None,
) -> None:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValueError(f"Sample directory does not exist: {sample_dir}")
    actual = {path.name for path in sample_dir.iterdir()}
    if actual != REQUIRED_FILES:
        raise ValueError(f"Expected exactly {sorted(REQUIRED_FILES)}, found {sorted(actual)}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("prompt.txt must not be empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_dir.name,
        expected_commit=expected_commit,
    )
    for role in ("input", "target"):
        observed = video_metadata(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[key]:
                raise ValueError(f"Declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - observed["fps"]) > 0.01:
            raise ValueError(f"Declared {role} fps does not match video")


def publish_sample(sample_dir: Path, destination_s3_uri: str, *, s3_client=None) -> str:
    """Validate and upload one sample, recovering only matching partial uploads."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    parsed = urlparse(destination_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {destination_s3_uri}")
    bucket = parsed.netloc
    sample_prefix = f"{parsed.path.strip('/')}/{sample_dir.name}"
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    prefix = f"{sample_prefix}/"
    existing_response = client.list_objects_v2(Bucket=bucket, Prefix=prefix)
    existing = {
        item["Key"].removeprefix(prefix): item["Size"]
        for item in existing_response.get("Contents", [])
    }
    unexpected = set(existing) - set(PUBLISH_FILES)
    if unexpected:
        raise FileExistsError(
            f"Published prefix has unexpected objects {sorted(unexpected)}: "
            f"s3://{bucket}/{sample_prefix}/"
        )
    for filename in PUBLISH_FILES:
        source = sample_dir / filename
        digest = _sha256_file(source)
        key = f"{sample_prefix}/{filename}"
        if filename in existing:
            head = client.head_object(Bucket=bucket, Key=key)
            if (
                int(head["ContentLength"]) != source.stat().st_size
                or head.get("Metadata", {}).get("sha256") != digest
            ):
                raise FileExistsError(f"Existing object does not match local sample: s3://{bucket}/{key}")
            continue
        client.upload_file(
            str(source),
            bucket,
            key,
            ExtraArgs={"Metadata": {"sha256": digest}},
        )
    for filename in PUBLISH_FILES:
        key = f"{sample_prefix}/{filename}"
        source = sample_dir / filename
        digest = _sha256_file(source)
        head = client.head_object(Bucket=bucket, Key=key)
        if (
            int(head["ContentLength"]) != source.stat().st_size
            or head.get("Metadata", {}).get("sha256") != digest
        ):
            raise RuntimeError(f"Uploaded object failed size/hash verification: s3://{bucket}/{key}")
    return f"s3://{bucket}/{sample_prefix}/"


def sample_exists(sample_id: str, destination_s3_uri: str, *, s3_client=None) -> bool:
    """Return true only for a complete, non-empty, metadata-valid published sample."""
    parsed = urlparse(destination_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {destination_s3_uri}")
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    prefix = f"{parsed.path.strip('/')}/{sample_id}/"
    response = client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix)
    objects = {item["Key"].removeprefix(prefix): item["Size"] for item in response.get("Contents", [])}
    if not objects:
        return False
    unexpected = set(objects) - set(PUBLISH_FILES)
    if unexpected:
        raise ValueError(f"Existing published sample is incomplete or invalid: s3://{parsed.netloc}/{prefix}")
    if set(objects) != set(PUBLISH_FILES):
        return False
    if any(size <= 0 for size in objects.values()):
        raise ValueError(f"Existing published sample has an empty object: s3://{parsed.netloc}/{prefix}")
    body = client.get_object(Bucket=parsed.netloc, Key=f"{prefix}metadata.json")["Body"].read()
    metadata = json.loads(body.decode("utf-8"))
    validate_metadata(metadata, sample_id)
    return True


def download_sample(sample_id: str, source_s3_uri: str, destination_root: Path, *, s3_client=None) -> Path:
    """Download one complete published sample for full local and task-specific validation."""
    parsed = urlparse(source_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {source_s3_uri}")
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    prefix = f"{parsed.path.strip('/')}/{sample_id}/"
    response = client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix)
    objects = {item["Key"].removeprefix(prefix) for item in response.get("Contents", [])}
    if objects != set(PUBLISH_FILES):
        raise ValueError(f"Published sample is incomplete or has extras: s3://{parsed.netloc}/{prefix}")
    destination = Path(destination_root) / sample_id
    destination.mkdir(parents=True, exist_ok=False)
    try:
        for filename in PUBLISH_FILES:
            key = f"{prefix}{filename}"
            client.download_file(
                parsed.netloc,
                key,
                str(destination / filename),
            )
            head = client.head_object(Bucket=parsed.netloc, Key=key)
            expected_digest = head.get("Metadata", {}).get("sha256")
            if not expected_digest or _sha256_file(destination / filename) != expected_digest:
                raise ValueError(f"Published object failed SHA-256 verification: s3://{parsed.netloc}/{key}")
        validate_sample(destination)
    except Exception:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return destination
