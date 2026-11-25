"""Task-local four-file media I/O layered on the canonical Metadata 1.2 core."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3
import cv2

from .base import validate_metadata

REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
PUBLISH_FILES = ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json")


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def video_metadata(path: Path) -> dict[str, int | float]:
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


def validate_sample(sample_dir: Path) -> None:
    sample_dir = Path(sample_dir)
    if not sample_dir.is_dir():
        raise ValueError(f"Sample directory does not exist: {sample_dir}")
    actual = {
        path.name for path in sample_dir.iterdir() if not path.name.startswith(".")
    }
    if actual != REQUIRED_FILES:
        raise ValueError(
            f"Expected exactly {sorted(REQUIRED_FILES)}, found {sorted(actual)}"
        )
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("prompt.txt must not be empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        require_1_2=True,
        canonical_order=True,
    )
    for role in ("input", "target"):
        observed = video_metadata(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[key]:
                raise ValueError(f"Declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - observed["fps"]) > 0.01:
            raise ValueError(f"Declared {role} fps does not match video")


def write_sample(sample: TaskSample, output_root: Path) -> Path:
    destination = Path(output_root) / sample.sample_id
    destination.mkdir(parents=True, exist_ok=False)
    for source, filename in (
        (sample.input_video, "input_video.mp4"),
        (sample.target_video, "target_video.mp4"),
    ):
        shutil.move(str(source), destination / filename)
    (destination / "prompt.txt").write_text(
        sample.prompt.strip() + "\n", encoding="utf-8"
    )
    (destination / "metadata.json").write_text(
        json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    validate_sample(destination)
    return destination


def publish_sample(sample_dir: Path, s3_uri: str, *, s3_client=None) -> str:
    """Validate and upload exactly one new sample; existing keys are never overwritten."""
    sample_dir = Path(sample_dir)
    validate_sample(sample_dir)
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    bucket = parsed.netloc
    sample_prefix = f"{parsed.path.strip('/')}/{sample_dir.name}"
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    existing = client.list_objects_v2(
        Bucket=bucket, Prefix=f"{sample_prefix}/", MaxKeys=1
    )
    if existing.get("KeyCount", 0):
        raise FileExistsError(
            f"Published sample already exists: s3://{bucket}/{sample_prefix}/"
        )
    for filename in PUBLISH_FILES:
        client.upload_file(
            str(sample_dir / filename), bucket, f"{sample_prefix}/{filename}"
        )
    for filename in PUBLISH_FILES:
        key = f"{sample_prefix}/{filename}"
        if client.head_object(Bucket=bucket, Key=key)["ContentLength"] <= 0:
            raise RuntimeError(f"Uploaded object is empty: s3://{bucket}/{key}")
    return f"s3://{bucket}/{sample_prefix}/"


def sample_exists(sample_id: str, s3_uri: str, *, s3_client=None) -> bool:
    """Return true only for a complete non-empty Metadata 1.2 sample."""
    parsed = urlparse(s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {s3_uri}")
    client = s3_client or boto3.client("s3", region_name="us-east-2")
    prefix = f"{parsed.path.strip('/')}/{sample_id}/"
    response = client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix)
    objects = {
        item["Key"].removeprefix(prefix): item["Size"]
        for item in response.get("Contents", [])
    }
    if not objects:
        return False
    if set(objects) != set(PUBLISH_FILES) or any(
        size <= 0 for size in objects.values()
    ):
        raise ValueError(
            f"Existing published sample is incomplete: s3://{parsed.netloc}/{prefix}"
        )
    body = client.get_object(Bucket=parsed.netloc, Key=f"{prefix}metadata.json")[
        "Body"
    ].read()
    metadata = json.loads(body.decode("utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_id,
        require_1_2=True,
        canonical_order=True,
    )
    return True
