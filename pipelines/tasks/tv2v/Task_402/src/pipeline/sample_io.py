"""Raw validation, browser-safe Input encoding, and create-only publication."""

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

from .config import (
    INPUT_OUTPUT_CODEC,
    INPUT_OUTPUT_PIXEL_FORMAT,
    INPUT_TRANSCODE_ARGS,
    INPUT_TRANSCODE_POLICY,
    MIN_NATIVE_FRAMES,
    OWNER_TAG_VALUE,
    TASK_ID,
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
    avg_frame_rate: str
    num_frames: int
    codec: str
    pixel_format: str
    stream_duration: str
    format_duration: str
    timeline_sha256: str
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
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,avg_frame_rate,nb_read_frames,duration",
            "-show_entries",
            "format=duration",
            "-of",
            "json",
            str(path),
        ]
    )
    payload = json.loads(result.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise ValueError(f"{path} must expose exactly one selected video stream")
    stream = streams[0]
    frame_rate = str(stream["avg_frame_rate"])
    timeline_payload = json.loads(_run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_frames",
            "-show_entries",
            "frame=best_effort_timestamp_time,pkt_duration_time",
            "-of",
            "json",
            str(path),
        ]
    ).stdout)
    timeline = [
        {
            "best_effort_timestamp_time": frame.get("best_effort_timestamp_time"),
            "pkt_duration_time": frame.get("pkt_duration_time"),
        }
        for frame in timeline_payload.get("frames", [])
    ]
    facts = VideoFacts(
        width=int(stream["width"]),
        height=int(stream["height"]),
        fps=float(Fraction(frame_rate)),
        avg_frame_rate=frame_rate,
        num_frames=int(stream["nb_read_frames"]),
        codec=str(stream.get("codec_name", "")),
        pixel_format=str(stream.get("pix_fmt", "")),
        stream_duration=str(stream.get("duration", "")),
        format_duration=str(payload.get("format", {}).get("duration", "")),
        timeline_sha256=hashlib.sha256(
            json.dumps(
                timeline,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
        sha256=sha256_file(path),
        size=path.stat().st_size,
    )
    if (
        min(facts.width, facts.height) <= 0
        or facts.fps <= 0
        or facts.num_frames < MIN_NATIVE_FRAMES
        or not facts.codec
        or facts.pixel_format in {"", "gray", "gray8", "monow", "monob"}
        or len(timeline) != facts.num_frames
        or any(frame["best_effort_timestamp_time"] is None for frame in timeline)
    ):
        raise ValueError(f"Task 402 native color-media contract differs for {path}: {facts}")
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


def _matches_inventory(facts: VideoFacts, expected: dict[str, Any]) -> bool:
    return (
        facts.width == int(expected["width"])
        and facts.height == int(expected["height"])
        and facts.avg_frame_rate == expected["avg_frame_rate"]
        and facts.num_frames == int(expected["num_frames"])
        and facts.codec == expected["codec"]
        and facts.pixel_format == expected["pixel_format"]
        and facts.stream_duration == expected["stream_duration"]
        and facts.format_duration == expected["format_duration"]
        and facts.timeline_sha256 == expected["timeline_sha256"]
        and facts.sha256 == expected["sha256"]
        and facts.size == int(expected["size"])
    )


def validate_inventory_facts(
    facts: VideoFacts, expected: dict[str, Any], *, role: str
) -> None:
    if not _matches_inventory(facts, expected):
        raise ValueError(f"{role} differs from the exact publisher member inventory")


def video_facts_record(facts: VideoFacts) -> dict[str, Any]:
    return {
        "width": facts.width,
        "height": facts.height,
        "avg_frame_rate": facts.avg_frame_rate,
        "num_frames": facts.num_frames,
        "codec": facts.codec,
        "pixel_format": facts.pixel_format,
        "stream_duration": facts.stream_duration,
        "format_duration": facts.format_duration,
        "timeline_sha256": facts.timeline_sha256,
        "sha256": facts.sha256,
        "size": facts.size,
        "full_decode": "PASS",
    }


def video_facts_from_record(value: dict[str, Any]) -> VideoFacts:
    return VideoFacts(
        width=int(value["width"]),
        height=int(value["height"]),
        fps=float(Fraction(str(value["avg_frame_rate"]))),
        avg_frame_rate=str(value["avg_frame_rate"]),
        num_frames=int(value["num_frames"]),
        codec=str(value["codec"]),
        pixel_format=str(value["pixel_format"]),
        stream_duration=str(value["stream_duration"]),
        format_duration=str(value["format_duration"]),
        timeline_sha256=str(value["timeline_sha256"]),
        sha256=str(value["sha256"]),
        size=int(value["size"]),
    )


def transcode_input(source: Path, destination: Path) -> VideoFacts:
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite Input transcode: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            *INPUT_TRANSCODE_ARGS,
            str(destination),
        ]
    )
    return probe_video(destination)


def validate_input_transcode(source: VideoFacts, output: VideoFacts) -> None:
    if output.codec != INPUT_OUTPUT_CODEC or output.pixel_format != INPUT_OUTPUT_PIXEL_FORMAT:
        raise ValueError(
            "Task 402 Input browser encoding must be H.264/yuv420p, got "
            f"{output.codec}/{output.pixel_format}"
        )
    if output.sha256 == source.sha256:
        raise ValueError("Task 402 Input browser encoding unexpectedly equals raw source bytes")
    for field in (
        "width",
        "height",
        "avg_frame_rate",
        "num_frames",
        "stream_duration",
        "format_duration",
        "timeline_sha256",
    ):
        if getattr(output, field) != getattr(source, field):
            raise ValueError(
                f"Task 402 {INPUT_TRANSCODE_POLICY} Input transform changed {field}"
            )


def validate_pair(input_facts: VideoFacts, target_facts: VideoFacts) -> None:
    if input_facts.sha256 == target_facts.sha256:
        raise ValueError("Task 402 publisher Target is byte-identical to Input")
    for field in (
        "width",
        "height",
        "avg_frame_rate",
        "num_frames",
        "stream_duration",
        "format_duration",
        "timeline_sha256",
    ):
        if getattr(input_facts, field) != getattr(target_facts, field):
            raise ValueError(f"Task 402 publisher pair does not preserve {field}")


def build_metadata(
    *,
    sample_id: str,
    task_id: str,
    task_name: str,
    dataset: str,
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
            "split": "publisher-unsplit",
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
                raise FileExistsError(f"refusing to overwrite sample: {destination}") from error
            raise
        return destination
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


def validate_sample(
    sample_dir: Path,
    *,
    expected_prompt: str,
    expected_metadata: dict[str, Any],
    expected_commit: str,
    expected_input: dict[str, Any],
    expected_target: dict[str, Any],
    full_decode: bool = True,
) -> tuple[VideoFacts, VideoFacts]:
    if not sample_dir.is_dir():
        raise ValueError(f"sample directory is absent: {sample_dir}")
    names = tuple(sorted(item.name for item in sample_dir.iterdir()))
    if names != tuple(sorted(FOUR_FILES)):
        raise ValueError(f"sample must contain exactly four files: {sample_dir}")
    if any((sample_dir / name).stat().st_size <= 0 for name in FOUR_FILES):
        raise ValueError(f"sample contains an empty file: {sample_dir}")
    if (sample_dir / "prompt.txt").read_text(encoding="utf-8") != expected_prompt + "\n":
        raise ValueError(f"ordered publisher Prompt bytes differ: {sample_dir}")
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
    if not _matches_inventory(input_facts, expected_input):
        raise ValueError("Input differs from the expected deterministic browser encoding")
    if not _matches_inventory(target_facts, expected_target):
        raise ValueError("Target differs from the exact publisher member inventory")
    validate_pair(input_facts, target_facts)
    return input_facts, target_facts


def _parse_s3_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.endswith("/"):
        raise ValueError("S3 prefix must be an s3:// URI ending in /")
    return parsed.netloc, parsed.path.lstrip("/")


def publish_sample_s3(client, sample_dir: Path, s3_prefix: str) -> list[dict[str, Any]]:
    from botocore.exceptions import ClientError

    bucket, prefix = _parse_s3_prefix(s3_prefix)
    records = []
    for name in FOUR_FILES:
        path = sample_dir / name
        expected_sha = sha256_file(path)
        key = f"{prefix}{sample_dir.name}/{name}"
        try:
            with path.open("rb") as source:
                response = client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=source,
                    ServerSideEncryption="AES256",
                    IfNoneMatch="*",
                    Metadata={"sha256": expected_sha},
                    Tagging=f"Owner={OWNER_TAG_VALUE}&Task={TASK_ID}",
                )
            version_id = response.get("VersionId")
            action = "created"
        except ClientError as error:
            code = error.response.get("Error", {}).get("Code")
            if code not in {"PreconditionFailed", "412"}:
                raise
            head = client.head_object(Bucket=bucket, Key=key)
            if (
                int(head["ContentLength"]) != path.stat().st_size
                or head.get("ServerSideEncryption") != "AES256"
                or head.get("Metadata", {}).get("sha256") != expected_sha
            ):
                raise FileExistsError(f"existing S3 object differs: s3://{bucket}/{key}")
            version_id = head.get("VersionId")
            action = "verified-existing"
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        tags = client.get_object_tagging(**request)
        tag_map = {item["Key"]: item["Value"] for item in tags["TagSet"]}
        if tag_map.get("Owner") != OWNER_TAG_VALUE:
            raise ValueError(f"S3 Owner tag differs for s3://{bucket}/{key}")
        remote = client.get_object(**request)
        body = remote["Body"]
        observed_size = 0
        observed_digest = hashlib.sha256()
        try:
            while chunk := body.read(8 * 1024 * 1024):
                observed_size += len(chunk)
                observed_digest.update(chunk)
        finally:
            body.close()
        if observed_size != path.stat().st_size or observed_digest.hexdigest() != expected_sha:
            raise ValueError(f"S3 readback differs for s3://{bucket}/{key}")
        records.append(
            {
                "key": key,
                "version_id": version_id,
                "size": observed_size,
                "sha256": expected_sha,
                "action": action,
            }
        )
    return records
