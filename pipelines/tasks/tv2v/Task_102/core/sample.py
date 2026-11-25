"""Task-agnostic four-file media, local-write, and S3-publish helpers."""

from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import imageio.v2 as imageio

from .base import validate_metadata


REQUIRED_FILES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
}
PUBLISH_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


@dataclass(frozen=True)
class TaskSample:
    sample_id: str
    prompt: str
    input_video: Path
    target_video: Path
    metadata: dict[str, Any]


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_video(path: str | Path) -> dict[str, int | float]:
    """Decode every frame and return independent media properties."""
    path = Path(path)
    reader = imageio.get_reader(path)
    try:
        metadata = reader.get_meta_data()
        frame_count = 0
        width = 0
        height = 0
        for frame in reader:
            if frame_count == 0:
                height, width = frame.shape[:2]
            elif frame.shape[0] != height or frame.shape[1] != width:
                raise ValueError(f"Video changes geometry during playback: {path}")
            frame_count += 1
    finally:
        reader.close()
    fps = float(metadata.get("fps", 0.0))
    if min(width, height, frame_count, fps) <= 0:
        raise ValueError(f"Invalid or empty video: {path}")
    return {
        "width": int(width),
        "height": int(height),
        "fps": fps,
        "num_frames": int(frame_count),
    }


def validate_sample(
    sample_dir: str | Path,
    *,
    expected_commit: str | None = None,
) -> dict[str, Any]:
    sample_dir = Path(sample_dir)
    actual = (
        {path.name for path in sample_dir.iterdir()} if sample_dir.is_dir() else set()
    )
    if actual != REQUIRED_FILES:
        raise ValueError(
            f"Expected exactly {sorted(REQUIRED_FILES)}, found {sorted(actual)}"
        )
    for name in REQUIRED_FILES:
        if (sample_dir / name).stat().st_size <= 0:
            raise ValueError(f"Canonical file is empty: {sample_dir / name}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8").strip()
    if not prompt:
        raise ValueError("prompt.txt must not be empty")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    observed = {}
    for role in ("input", "target"):
        observed[role] = inspect_video(sample_dir / f"{role}_video.mp4")
        declared = metadata["media"][role]
        for key in ("width", "height", "num_frames"):
            if int(declared[key]) != observed[role][key]:
                raise ValueError(f"Declared {role} {key} does not match video")
        if abs(float(declared["fps"]) - float(observed[role]["fps"])) > 0.01:
            raise ValueError(f"Declared {role} fps does not match video")
    return {
        "sample_id": sample_dir.name,
        "prompt": prompt,
        "metadata": metadata,
        "media": observed,
        "files": {
            name: {
                "bytes": (sample_dir / name).stat().st_size,
                "sha256": sha256_file(sample_dir / name),
            }
            for name in sorted(REQUIRED_FILES)
        },
    }


def write_sample(sample: TaskSample, output_root: str | Path) -> Path:
    """Write in a sibling staging directory, validate, then atomically publish."""
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample.sample_id
    if destination.exists():
        raise FileExistsError(f"Sample destination already exists: {destination}")
    staging_root = Path(
        tempfile.mkdtemp(prefix=f".{sample.sample_id}.", dir=output_root)
    )
    staging = staging_root / sample.sample_id
    staging.mkdir()
    try:
        shutil.copy2(sample.input_video, staging / "input_video.mp4")
        shutil.copy2(sample.target_video, staging / "target_video.mp4")
        (staging / "prompt.txt").write_text(
            sample.prompt.strip() + "\n",
            encoding="utf-8",
        )
        (staging / "metadata.json").write_text(
            json.dumps(sample.metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        validate_sample(
            staging,
            expected_commit=sample.metadata["pipeline"]["commit"],
        )
        staging.rename(destination)
        staging_root.rmdir()
    except Exception:
        shutil.rmtree(staging_root, ignore_errors=True)
        raise
    return destination


def _s3_sample_state(
    sample_id: str,
    destination_s3_uri: str,
    *,
    s3_client: Any,
) -> dict[str, Any]:
    parsed = urlparse(destination_s3_uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"Invalid S3 URI: {destination_s3_uri}")
    root = parsed.path.strip("/")
    prefix = f"{root}/{sample_id}/" if root else f"{sample_id}/"
    response = s3_client.list_objects_v2(Bucket=parsed.netloc, Prefix=prefix)
    objects = {
        item["Key"].removeprefix(prefix): {
            "key": item["Key"],
            "bytes": int(item["Size"]),
        }
        for item in response.get("Contents", [])
    }
    unexpected = set(objects) - set(PUBLISH_FILES)
    if unexpected:
        raise FileExistsError(f"S3 sample has unexpected objects: {sorted(unexpected)}")
    return {
        "bucket": parsed.netloc,
        "prefix": prefix,
        "objects": objects,
    }


def publish_sample(
    sample_dir: str | Path,
    destination_s3_uri: str,
    *,
    s3_client: Any | None = None,
) -> dict[str, Any]:
    """Upload missing objects and never overwrite an existing object."""
    if s3_client is None:
        import boto3

        s3_client = boto3.client("s3", region_name="us-east-2")
    sample_dir = Path(sample_dir)
    validation = validate_sample(sample_dir)
    remote = _s3_sample_state(
        sample_dir.name,
        destination_s3_uri,
        s3_client=s3_client,
    )
    uploaded = []
    skipped = []
    for filename in PUBLISH_FILES:
        local = sample_dir / filename
        local_digest = validation["files"][filename]["sha256"]
        existing = remote["objects"].get(filename)
        key = f"{remote['prefix']}{filename}"
        if existing:
            head = s3_client.head_object(Bucket=remote["bucket"], Key=key)
            if (
                int(head["ContentLength"]) != local.stat().st_size
                or head.get("Metadata", {}).get("sha256") != local_digest
            ):
                raise FileExistsError(
                    "Existing object differs; overwrite forbidden: "
                    f"s3://{remote['bucket']}/{key}"
                )
            skipped.append(filename)
            continue
        s3_client.upload_file(
            str(local),
            remote["bucket"],
            key,
            ExtraArgs={
                "Metadata": {
                    "sha256": local_digest,
                    "sample-id": sample_dir.name,
                }
            },
        )
        uploaded.append(filename)
    for filename in PUBLISH_FILES:
        local = sample_dir / filename
        key = f"{remote['prefix']}{filename}"
        head = s3_client.head_object(Bucket=remote["bucket"], Key=key)
        if (
            int(head["ContentLength"]) != local.stat().st_size
            or head.get("Metadata", {}).get("sha256")
            != validation["files"][filename]["sha256"]
        ):
            raise RuntimeError(f"Uploaded object failed verification: {key}")
    return {
        "sample_id": sample_dir.name,
        "s3_uri": f"s3://{remote['bucket']}/{remote['prefix']}",
        "uploaded": uploaded,
        "skipped": skipped,
        "files": validation["files"],
    }
