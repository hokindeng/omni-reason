"""Task 403 four-file validation, atomic publication, and create-only S3 upload."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from botocore.exceptions import ClientError

from core import compute_sample_fingerprint, validate_metadata

from .config import (
    HEIGHT,
    OWNER_TAG_VALUE,
    PRESENTATION_FPS,
    SAMPLE_FRAMES,
    VIDEO_PIXEL_FORMAT,
    WIDTH,
)
from .source import sha256_file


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
    duration_seconds: float
    codec: str
    pixel_format: str
    faststart: bool
    sha256: str
    bytes: int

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
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )


def _mp4_atom_offsets(path: Path) -> dict[bytes, int]:
    offsets: dict[bytes, int] = {}
    file_size = path.stat().st_size
    with path.open("rb") as handle:
        position = 0
        while position + 8 <= file_size:
            handle.seek(position)
            header = handle.read(8)
            if len(header) != 8:
                break
            size32, kind = struct.unpack(">I4s", header)
            header_size = 8
            if size32 == 1:
                extended = handle.read(8)
                if len(extended) != 8:
                    break
                size = struct.unpack(">Q", extended)[0]
                header_size = 16
            elif size32 == 0:
                size = file_size - position
            else:
                size = size32
            if size < header_size or position + size > file_size:
                break
            offsets.setdefault(kind, position)
            position += size
    return offsets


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
        raise ValueError(f"video must expose exactly one selected stream: {path}")
    stream = streams[0]
    atoms = _mp4_atom_offsets(path)
    fps = float(Fraction(stream["avg_frame_rate"]))
    facts = VideoFacts(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=fps,
        num_frames=int(stream["nb_read_frames"]),
        duration_seconds=float(stream.get("duration", 0.0)),
        codec=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        faststart=b"moov" in atoms and b"mdat" in atoms and atoms[b"moov"] < atoms[b"mdat"],
        sha256=sha256_file(path),
        bytes=path.stat().st_size,
    )
    expected_duration = SAMPLE_FRAMES / PRESENTATION_FPS
    if (
        facts.width != WIDTH
        or facts.height != HEIGHT
        or abs(facts.fps - PRESENTATION_FPS) > 1e-6
        or facts.num_frames != SAMPLE_FRAMES
        or abs(facts.duration_seconds - expected_duration) > 1.0 / PRESENTATION_FPS
        or facts.codec != "h264"
        or facts.pixel_format != VIDEO_PIXEL_FORMAT
        or not facts.faststart
    ):
        raise ValueError(f"Task 403 media contract differs for {path}: {facts}")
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


def validate_sample(
    sample_dir: Path,
    *,
    expected_prompt: str,
    expected_metadata: dict[str, Any] | None,
    expected_commit: str,
    full_decode: bool = True,
) -> tuple[VideoFacts, VideoFacts, dict[str, Any]]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is absent: {sample_dir}")
    names = tuple(sorted(item.name for item in sample_dir.iterdir()))
    if names != tuple(sorted(FOUR_FILES)):
        raise ValueError(f"sample must contain exactly four files: {sample_dir}")
    if any((sample_dir / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {sample_dir}")
    prompt = (sample_dir / "prompt.txt").read_bytes()
    if prompt != expected_prompt.encode("utf-8"):
        raise ValueError(f"Task 403 Prompt bytes differ: {sample_dir}")
    metadata = json.loads((sample_dir / "metadata.json").read_text(encoding="utf-8"))
    if expected_metadata is not None and metadata != expected_metadata:
        raise ValueError(f"Task 403 metadata differs: {sample_dir}")
    validate_metadata(
        metadata,
        sample_id=sample_dir.name,
        expected_commit=expected_commit,
        require_1_2=True,
    )
    input_facts = probe_video(sample_dir / "input_video.mp4", full_decode=full_decode)
    target_facts = probe_video(sample_dir / "target_video.mp4", full_decode=full_decode)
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
        raise ValueError("Task 403 Input/Target alignment contract differs")
    if input_facts.sha256 == target_facts.sha256:
        raise ValueError("Task 403 Input and Target are unexpectedly byte-identical")
    return input_facts, target_facts, metadata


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
        (temporary / "prompt.txt").write_bytes(prompt.encode("utf-8"))
        (temporary / "metadata.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        try:
            os.rename(temporary, destination)
        except OSError as error:
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite sample: {destination}") from error
            raise
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must be an s3:// URI ending in /")
    return parsed.netloc, parsed.path.lstrip("/")


def _readback_sha256(client, *, bucket: str, key: str, version_id: str | None) -> tuple[int, str]:
    request: dict[str, str] = {"Bucket": bucket, "Key": key}
    if version_id:
        request["VersionId"] = version_id
    response = client.get_object(**request)
    body = response["Body"]
    digest = hashlib.sha256()
    size = 0
    try:
        for chunk in iter(lambda: body.read(1024 * 1024), b""):
            digest.update(chunk)
            size += len(chunk)
    finally:
        body.close()
    return size, digest.hexdigest()


def publish_sample_s3(client, sample_dir: Path, s3_prefix: str) -> list[dict[str, Any]]:
    bucket, prefix = parse_s3_prefix(s3_prefix)
    records: list[dict[str, Any]] = []
    for name in FOUR_FILES:
        path = sample_dir / name
        expected_sha = sha256_file(path)
        key = f"{prefix}{sample_dir.name}/{name}"
        try:
            with path.open("rb") as handle:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=handle,
                    ContentLength=path.stat().st_size,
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
        request: dict[str, str] = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        head = client.head_object(**request)
        tags = {
            item["Key"]: item["Value"]
            for item in client.get_object_tagging(**request)["TagSet"]
        }
        if (
            tags.get("Owner") != OWNER_TAG_VALUE
            or head.get("ServerSideEncryption") != "AES256"
            or int(head.get("ContentLength", -1)) != path.stat().st_size
            or head.get("Metadata", {}).get("sha256") != expected_sha
        ):
            raise ValueError(f"S3 Task 403 object identity/policy differs: s3://{bucket}/{key}")
        observed_size, observed_sha = _readback_sha256(
            client, bucket=bucket, key=key, version_id=version_id
        )
        if observed_size != path.stat().st_size or observed_sha != expected_sha:
            raise ValueError(f"S3 Task 403 readback differs: s3://{bucket}/{key}")
        records.append(
            {
                "key": key,
                "version_id": version_id,
                "bytes": observed_size,
                "sha256": observed_sha,
                "etag": str(head.get("ETag", "")).strip('"'),
                "action": action,
            }
        )
    return records
