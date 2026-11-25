"""Task-local five-part RV2V artifact handling and conditional S3 publication."""

from __future__ import annotations

import hashlib
import json
import mimetypes
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import boto3
import cv2
from botocore.exceptions import ClientError

from .base import compute_sample_fingerprint, validate_sample_directory

CORE_FILES = {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    input_video: Path
    target_video: Path
    prompt: str
    reference_root: Path
    metadata: dict[str, Any]


def canonical_fingerprint(metadata: dict[str, Any]) -> str:
    return compute_sample_fingerprint(metadata)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def video_metadata(path: Path) -> dict[str, int | float]:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"unreadable video: {path}")
    observed = {
        "width": int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": float(capture.get(cv2.CAP_PROP_FPS)),
        "num_frames": int(capture.get(cv2.CAP_PROP_FRAME_COUNT)),
    }
    capture.release()
    if min(observed.values()) <= 0:
        raise ValueError(f"invalid media properties: {path}: {observed}")
    return observed


def validate_sample(directory: Path, expected_commit: str | None = None) -> None:
    validate_sample_directory(directory, expected_commit=expected_commit)
    try:
        (directory / "prompt.txt").read_text(encoding="utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("prompt is not UTF-8") from error
    metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
    task = metadata["task"]
    if not re.fullmatch(
        rf"{re.escape(task['id'])}_{re.escape(task['name'])}_\d{{9}}", directory.name
    ):
        raise ValueError("sample_id is not canonical")
    for role in ("input", "target"):
        observed = video_metadata(directory / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(observed[key]) != int(declared[key]):
                raise ValueError(f"{role} {key} mismatch")
        if abs(float(observed["fps"]) - float(declared["fps"])) > 0.01:
            raise ValueError(f"{role} fps mismatch")


def write_sample(sample: TaskSample, output_root: Path) -> tuple[Path, bool]:
    destination = output_root / sample.sample_id
    expected_commit = sample.metadata["pipeline"]["commit"]
    if destination.exists():
        validate_sample(destination, expected_commit)
        return destination, True
    output_root.mkdir(parents=True, exist_ok=True)
    parent = Path(tempfile.mkdtemp(prefix=f".{sample.sample_id}-", dir=output_root))
    temporary = parent / sample.sample_id
    temporary.mkdir()
    try:
        shutil.copy2(sample.input_video, temporary / "input_video.mp4")
        shutil.copy2(sample.target_video, temporary / "target_video.mp4")
        shutil.copytree(sample.reference_root, temporary / "reference")
        (temporary / "prompt.txt").write_bytes(sample.prompt.encode("utf-8"))
        (temporary / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(temporary, expected_commit)
        temporary.rename(destination)
        parent.rmdir()
    except Exception:
        shutil.rmtree(parent, ignore_errors=True)
        raise
    return destination, False


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    match = re.fullmatch(r"s3://([^/]+)/(.+?)/?", uri)
    if not match:
        raise ValueError(f"invalid S3 URI: {uri}")
    return match.group(1), match.group(2).rstrip("/")


def _remote_sha256(client: Any, bucket: str, key: str) -> str:
    digest = hashlib.sha256()
    body = client.get_object(Bucket=bucket, Key=key)["Body"]
    for chunk in iter(lambda: body.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _payload_files(directory: Path) -> list[tuple[str, Path]]:
    files = [(name, directory / name) for name in sorted(CORE_FILES)]
    files.extend(
        (path.relative_to(directory).as_posix(), path)
        for path in sorted((directory / "reference").rglob("*"))
        if path.is_file()
    )
    return files


def publish_sample_s3(
    directory: Path,
    prefix: str,
    *,
    profile: str | None = None,
    tagging: str | None = None,
) -> list[dict[str, Any]]:
    """Conditionally publish one valid RV2V sample and verify every exact byte."""

    validate_sample(directory)
    bucket, root = _parse_s3_uri(prefix)
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    client = session.client("s3")
    result: list[dict[str, Any]] = []
    for relative, path in _payload_files(directory):
        key = f"{root}/{directory.name}/{relative}"
        digest = sha256_file(path)
        size = path.stat().st_size
        skipped = False
        try:
            head = client.head_object(Bucket=bucket, Key=key)
            if int(head["ContentLength"]) != size or _remote_sha256(
                client, bucket, key
            ) != digest:
                raise ValueError(
                    f"refusing to overwrite mismatched S3 object: s3://{bucket}/{key}"
                )
            skipped = True
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "404",
                "NoSuchKey",
                "NotFound",
            }:
                raise
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            with path.open("rb") as stream:
                put_arguments: dict[str, Any] = {
                    "Bucket": bucket,
                    "Key": key,
                    "Body": stream,
                    "IfNoneMatch": "*",
                    "Metadata": {"sha256": digest},
                    "ContentType": content_type,
                }
                if tagging is not None:
                    put_arguments["Tagging"] = tagging
                client.put_object(**put_arguments)
            head = client.head_object(Bucket=bucket, Key=key)
        if int(head["ContentLength"]) != size or _remote_sha256(
            client, bucket, key
        ) != digest:
            raise ValueError(f"S3 readback mismatch: s3://{bucket}/{key}")
        result.append(
            {
                "uri": f"s3://{bucket}/{key}",
                "bytes": size,
                "sha256": digest,
                "version_id": head.get("VersionId"),
                "skipped": skipped,
            }
        )
    return result
