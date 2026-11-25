"""Four-file validation, atomic publication, and create-only S3 upload."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from core import compute_sample_fingerprint, validate_metadata
from botocore.exceptions import ClientError

from .config import (
    EXPECTED_FPS,
    EXPECTED_FRAMES,
    EXPECTED_HEIGHT,
    EXPECTED_WIDTH,
    OWNER_TAG_VALUE,
)
from .s3_source import sha256_file


FOUR_FILES = (
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
)


@dataclass(frozen=True)
class VideoFacts:
    width: int
    height: int
    fps: float
    num_frames: int
    codec: str
    pixel_format: str
    duration_seconds: float
    sha256: str
    size: int

    def metadata(self, role: str) -> dict[str, Any]:
        return {
            "file": f"{role}_video.mp4",
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "num_frames": self.num_frames,
        }


def _run(command: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def probe_video(path: Path, *, full_decode: bool = True) -> VideoFacts:
    result = _run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-count_frames",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,duration",
            "-of",
            "json",
            str(path),
        ]
    )
    streams = json.loads(result.stdout).get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"{path} must expose exactly one selected video stream")
    stream = streams[0]
    fps = float(Fraction(stream["avg_frame_rate"]))
    facts = VideoFacts(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        num_frames=int(stream["nb_read_frames"]),
        codec=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        duration_seconds=float(stream.get("duration", 0.0)),
        sha256=sha256_file(path),
        size=path.stat().st_size,
    )
    if (
        facts.width != EXPECTED_WIDTH
        or facts.height != EXPECTED_HEIGHT
        or abs(facts.fps - EXPECTED_FPS) > 1e-6
        or facts.num_frames != EXPECTED_FRAMES
        or facts.codec != "h264"
        or facts.pixel_format != "yuv420p"
    ):
        raise ValueError(f"Task 154 media contract differs for {path}: {facts}")
    if full_decode:
        _run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(path),
                "-map",
                "0:v:0",
                "-f",
                "null",
                "-",
            ]
        )
    return facts


def validate_sample(
    sample_dir: Path,
    *,
    expected_prompt: str,
    expected_metadata: dict[str, Any],
    expected_commit: str,
    expected_input_sha256: str | None = None,
    expected_target_sha256: str | None = None,
    full_decode: bool = True,
) -> tuple[VideoFacts, VideoFacts]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is absent: {sample_dir}")
    names = tuple(sorted(item.name for item in sample_dir.iterdir()))
    if names != tuple(sorted(FOUR_FILES)):
        raise ValueError(f"sample must contain exactly four files: {sample_dir}")
    if any((sample_dir / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {sample_dir}")
    prompt = (sample_dir / "prompt.txt").read_text(encoding="utf-8")
    if prompt != expected_prompt + "\n":
        raise ValueError(f"prompt bytes differ: {sample_dir}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if metadata != expected_metadata:
        raise ValueError(f"metadata differs: {sample_dir}")
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_facts = probe_video(sample_dir / "input_video.mp4", full_decode=full_decode)
    target_facts = probe_video(sample_dir / "target_video.mp4", full_decode=full_decode)
    if expected_input_sha256 is not None and input_facts.sha256 != expected_input_sha256:
        raise ValueError("Input SHA-256 differs from the exact source member")
    if expected_target_sha256 is not None and target_facts.sha256 != expected_target_sha256:
        raise ValueError("Target SHA-256 differs from the exact source member")
    if input_facts.sha256 == target_facts.sha256:
        raise ValueError("Task 154 stylized Target is unexpectedly byte-identical to Input")
    if (
        input_facts.width,
        input_facts.height,
        input_facts.fps,
        input_facts.num_frames,
    ) != (
        target_facts.width,
        target_facts.height,
        target_facts.fps,
        target_facts.num_frames,
    ):
        raise ValueError("Task 154 Input and Target time/geometry contracts differ")
    return input_facts, target_facts


def build_metadata(
    *,
    sample_id: str,
    task_id: str,
    task_name: str,
    dataset: str,
    split: str,
    source_id: str,
    source_uri: str,
    pipeline_name: str,
    pipeline_version: str,
    pipeline_commit: str,
    optional: dict[str, Any],
    input_facts: VideoFacts,
    target_facts: VideoFacts,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "schema_version": "1.2",
        "sample_id": sample_id,
        "task": {"id": task_id, "name": task_name, "modality": "v2v"},
        "source": {
            "dataset": dataset,
            "split": split,
            "sample_id": source_id,
            "uri": source_uri,
        },
        "media": {
            "input": input_facts.metadata("input"),
            "target": target_facts.metadata("target"),
        },
        "pipeline": {
            "name": pipeline_name,
            "version": pipeline_version,
            "commit": pipeline_commit,
        },
        "optional": optional,
        "identity": {"sample_fingerprint": "0" * 64},
    }
    metadata["identity"]["sample_fingerprint"] = compute_sample_fingerprint(metadata)
    validate_metadata(
        metadata,
        sample_id=sample_id,
        expected_commit=pipeline_commit,
        require_1_2=True,
    )
    return metadata


def publish_atomic_sample(
    *,
    output_root: Path,
    sample_id: str,
    input_video: Path,
    target_video: Path,
    prompt: str,
    metadata: dict[str, Any],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    destination = output_root / sample_id
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite sample: {destination}")
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.", dir=output_root))
    try:
        shutil.copyfile(input_video, temporary / "input_video.mp4")
        shutil.copyfile(target_video, temporary / "target_video.mp4")
        (temporary / "prompt.txt").write_text(prompt + "\n", encoding="utf-8")
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            os.rename(temporary, destination)
        except OSError as error:
            if destination.exists():
                raise FileExistsError(
                    f"refusing to overwrite sample: {destination}"
                ) from error
            raise
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must be an s3:// URI ending in /")
    return parsed.netloc, parsed.path.lstrip("/")


def publish_sample_s3(client, sample_dir: Path, s3_prefix: str) -> list[dict[str, Any]]:
    bucket, prefix = _parse_s3_prefix(s3_prefix)
    records = []
    for name in FOUR_FILES:
        path = sample_dir / name
        expected_sha = sha256_file(path)
        key = f"{prefix}{sample_dir.name}/{name}"
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=path.read_bytes(),
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                Metadata={"sha256": expected_sha},
                Tagging=f"Owner={OWNER_TAG_VALUE}",
            )
            version_id = response.get("VersionId")
            action = "created"
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in {"PreconditionFailed", "412"}:
                raise
            head = client.head_object(Bucket=bucket, Key=key)
            version_id = head.get("VersionId")
            action = "verified-existing"
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        tag_response = client.get_object_tagging(**request)
        tags = {item["Key"]: item["Value"] for item in tag_response["TagSet"]}
        if tags.get("Owner") != OWNER_TAG_VALUE:
            raise ValueError(f"S3 Owner tag differs for s3://{bucket}/{key}")
        remote = client.get_object(**request)
        body = remote["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        if (
            len(payload) != path.stat().st_size
            or hashlib.sha256(payload).hexdigest() != expected_sha
        ):
            raise ValueError(f"S3 readback differs for s3://{bucket}/{key}")
        records.append(
            {
                "key": key,
                "version_id": version_id,
                "size": len(payload),
                "sha256": expected_sha,
                "action": action,
            }
        )
    return records
