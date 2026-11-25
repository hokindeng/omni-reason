#!/usr/bin/env python3
"""Create a no-overwrite, lossless Raw container repair at a versioned URI."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
import imageio_ffmpeg

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import sha256_file, video_metadata  # noqa: E402
from scripts.intake_source import decoded_frame_count, fixed_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    AWS_OWNER_TAGGING,
    RAW_CLIP_REPAIRS,
    VIDEO_FPS,
)
from src.pipeline.manifest import load_manifest, select_candidates  # noqa: E402


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "selected_manifest_v2.json"
    )
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists; choose a new exact path")
    repair = RAW_CLIP_REPAIRS.get(args.source_id)
    if repair is None:
        parser.error("source ID has no frozen Raw repair")
    manifest = load_manifest(args.manifest)
    candidate = select_candidates(manifest, source_ids=[args.source_id])[0]
    process = manifest["processes"][candidate["process_index"]]
    if candidate["raw_clip_uri"] != repair["target_uri"]:
        raise ValueError("manifest does not bind the frozen repair target")

    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    s3 = session.client("s3")
    source_bucket, source_key = parse_s3(repair["source_uri"])
    target_bucket, target_key = parse_s3(repair["target_uri"])
    source_head = s3.head_object(Bucket=source_bucket, Key=source_key)
    if source_head.get("VersionId") != repair["source_version_id"]:
        raise ValueError("repair source VersionId drift")
    if source_head.get("Metadata", {}).get("clip-sha256") != repair["source_sha256"]:
        raise ValueError("repair source SHA metadata drift")
    try:
        target_head = s3.head_object(Bucket=target_bucket, Key=target_key)
    except s3.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {
            "404",
            "NoSuchKey",
            "NotFound",
        }:
            raise
    else:
        expected = {
            **fixed_metadata(candidate, process),
            "repair-method": repair["method"],
            "repair-source-sha256": repair["source_sha256"],
            "repair-source-version": repair["source_version_id"],
        }
        if any(
            target_head.get("Metadata", {}).get(key) != value
            for key, value in expected.items()
        ):
            raise ValueError("existing repair target metadata drift")
        target_sha = target_head.get("Metadata", {}).get("clip-sha256")
        if not target_sha or len(target_sha) != 64:
            raise ValueError("existing repair target lacks clip SHA-256")
        result = {
            "schema": "task289-raw-container-repair/1",
            "source_id": args.source_id,
            "source_uri": repair["source_uri"],
            "source_version_id": repair["source_version_id"],
            "target_uri": repair["target_uri"],
            "target_version_id": target_head.get("VersionId"),
            "target_sha256": target_sha,
            "target_bytes": int(target_head["ContentLength"]),
            "method": repair["method"],
            "status": "skipped",
        }
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, sort_keys=True))
        return

    with tempfile.TemporaryDirectory(prefix="task289-raw-repair-") as temporary_name:
        temporary = Path(temporary_name)
        source = temporary / "source.mp4"
        target = temporary / "target.mp4"
        s3.download_file(
            source_bucket,
            source_key,
            str(source),
            ExtraArgs={"VersionId": repair["source_version_id"]},
        )
        if sha256_file(source) != repair["source_sha256"]:
            raise ValueError("downloaded repair source SHA-256 drift")
        subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-y",
                "-loglevel",
                "error",
                "-i",
                str(source),
                "-map",
                "0:v:0",
                "-an",
                "-c:v",
                "copy",
                "-movflags",
                "+faststart",
                str(target),
            ],
            check=True,
        )
        source_media = video_metadata(source)
        target_media = video_metadata(target)
        for key in ("width", "height"):
            if int(source_media[key]) != int(target_media[key]):
                raise ValueError(f"lossless repair {key} drift")
        if abs(float(target_media["fps"]) - VIDEO_FPS) > 0.01:
            raise ValueError("lossless repair FPS drift")
        expected_frames = int(process["expected_num_frames"])
        if int(target_media["num_frames"]) != expected_frames:
            raise ValueError("lossless repair declared frame-count drift")
        if decoded_frame_count(target) != expected_frames:
            raise ValueError("lossless repair decoded frame-count drift")
        target_sha = sha256_file(target)
        metadata = {
            **fixed_metadata(candidate, process),
            "clip-sha256": target_sha,
            "repair-method": repair["method"],
            "repair-source-sha256": repair["source_sha256"],
            "repair-source-version": repair["source_version_id"],
        }
        s3.upload_file(
            str(target),
            target_bucket,
            target_key,
            ExtraArgs={
                "ContentType": "video/mp4",
                "Metadata": metadata,
                "Tagging": AWS_OWNER_TAGGING,
            },
        )
        target_head = s3.head_object(Bucket=target_bucket, Key=target_key)
        if int(target_head["ContentLength"]) != target.stat().st_size:
            raise ValueError("repair upload size drift")
        if target_head.get("Metadata", {}).get("clip-sha256") != target_sha:
            raise ValueError("repair upload SHA metadata drift")
        result = {
            "schema": "task289-raw-container-repair/1",
            "source_id": args.source_id,
            "source_uri": repair["source_uri"],
            "source_version_id": repair["source_version_id"],
            "target_uri": repair["target_uri"],
            "target_version_id": target_head.get("VersionId"),
            "target_sha256": target_sha,
            "target_bytes": int(target_head["ContentLength"]),
            "method": repair["method"],
            "status": "uploaded",
        }
    args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
