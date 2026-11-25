#!/usr/bin/env python3
"""Authenticated, no-overwrite Assembly101 clip intake into canonical Raw S3."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import boto3
import cv2
import imageio_ffmpeg
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from core.base import sha256_file, video_metadata  # noqa: E402
from src.pipeline.config import (  # noqa: E402
    AWS_OWNER_TAGGING,
    ENCODER_PRESET,
    HF_REPOSITORY,
    HF_REVISION,
    INPUT_CRF,
    MANIFEST_URI,
    VIDEO_FPS,
)
from src.pipeline.manifest import load_manifest, select_candidates  # noqa: E402


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def ffprobe(path: Path) -> dict:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,width,height,r_frame_rate,avg_frame_rate,nb_frames",
            "-of",
            "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    return json.loads(result.stdout)


def require_video_only(path: Path) -> None:
    streams = ffprobe(path).get("streams", [])
    video = [stream for stream in streams if stream.get("codec_type") == "video"]
    audio = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(video) != 1 or audio:
        raise ValueError(f"expected exactly one video stream and no audio: {path}")


def render_clip(source: Path, destination: Path, start_frame: int, end_frame: int) -> None:
    subprocess.run(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(source),
            "-vf",
            (
                f"trim=start_frame={start_frame}:end_frame={end_frame},"
                f"setpts=N/({VIDEO_FPS}*TB)"
            ),
            "-an",
            "-fps_mode",
            "cfr",
            "-r",
            str(VIDEO_FPS),
            "-c:v",
            "libx264",
            "-preset",
            ENCODER_PRESET,
            "-crf",
            str(INPUT_CRF),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(destination),
        ],
        check=True,
    )


def decoded_frame_count(path: Path) -> int:
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot decode clip: {path}")
    count = 0
    while True:
        ok, _ = capture.read()
        if not ok:
            break
        count += 1
    capture.release()
    return count


def fixed_metadata(candidate: dict, process: dict) -> dict[str, str]:
    return {
        "candidate-id": candidate["source_id"],
        "upstream-sha256": candidate["upstream"]["sha256"],
        "hf-revision": HF_REVISION,
        "crop-start-60": str(process["crop"]["source_start_frame_60"]),
        "crop-end-60": str(process["crop"]["source_end_frame_60_exclusive"]),
        "crop-boundary-policy": str(process["crop"]["boundary_policy"]),
        "frame-count": str(process["expected_num_frames"]),
        "fps": str(VIDEO_FPS),
    }


def validate_existing_head(head: dict, expected: dict[str, str]) -> None:
    metadata = head.get("Metadata", {})
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise ValueError(f"existing Raw object metadata mismatch for {key}")
    clip_sha = metadata.get("clip-sha256")
    if not clip_sha or len(clip_sha) != 64:
        raise ValueError("existing Raw object lacks clip SHA-256")


def upload_manifest(s3, path: Path) -> dict:
    bucket, key = parse_s3(MANIFEST_URI)
    digest = sha256_file(path)
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except s3.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if head.get("Metadata", {}).get("sha256") != digest or int(
            head["ContentLength"]
        ) != path.stat().st_size:
            raise ValueError("existing Raw manifest differs; overwrite refused")
        return {"uri": MANIFEST_URI, "status": "skipped", "sha256": digest}
    s3.upload_file(
        str(path),
        bucket,
        key,
        ExtraArgs={
            "ContentType": "application/json",
            "Metadata": {"sha256": digest, "schema": "task289-source-manifest-3"},
            "Tagging": AWS_OWNER_TAGGING,
        },
    )
    head = s3.head_object(Bucket=bucket, Key=key)
    if int(head["ContentLength"]) != path.stat().st_size:
        raise ValueError("Raw manifest upload size mismatch")
    return {
        "uri": MANIFEST_URI,
        "status": "uploaded",
        "sha256": digest,
        "version_id": head.get("VersionId"),
        "etag": head.get("ETag", "").strip('"'),
    }


def intake_one(s3, candidate: dict, process: dict) -> dict:
    bucket, key = parse_s3(candidate["raw_clip_uri"])
    expected = fixed_metadata(candidate, process)
    try:
        head = s3.head_object(Bucket=bucket, Key=key)
    except s3.exceptions.ClientError as error:
        if error.response.get("Error", {}).get("Code") not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        validate_existing_head(head, expected)
        return {
            "source_id": candidate["source_id"],
            "uri": candidate["raw_clip_uri"],
            "status": "skipped",
            "size": int(head["ContentLength"]),
            "sha256": head["Metadata"]["clip-sha256"],
            "version_id": head.get("VersionId"),
            "etag": head.get("ETag", "").strip('"'),
        }

    with tempfile.TemporaryDirectory(prefix="task289-intake-") as temporary_name:
        temporary = Path(temporary_name)
        source = Path(
            hf_hub_download(
                repo_id=HF_REPOSITORY,
                filename=candidate["upstream"]["path"],
                repo_type="dataset",
                revision=HF_REVISION,
                local_dir=temporary / "hf",
            )
        )
        if source.stat().st_size != int(candidate["upstream"]["size"]):
            raise ValueError("upstream source size mismatch")
        if sha256_file(source) != candidate["upstream"]["sha256"]:
            raise ValueError("upstream source SHA-256 mismatch")
        source_media = video_metadata(source)
        if abs(float(source_media["fps"]) - VIDEO_FPS) > 0.01:
            raise ValueError("upstream source is not 60 fps")
        if int(source_media["num_frames"]) < int(
            process["crop"]["source_end_frame_60_exclusive"]
        ):
            raise ValueError("assembly crop exceeds decoded upstream frames")
        require_video_only(source)
        clip = temporary / "assembly_clip.mp4"
        render_clip(
            source,
            clip,
            int(process["crop"]["source_start_frame_60"]),
            int(process["crop"]["source_end_frame_60_exclusive"]),
        )
        clip_media = video_metadata(clip)
        if clip_media["width"] != source_media["width"] or clip_media["height"] != source_media["height"]:
            raise ValueError("clip geometry drift")
        if abs(float(clip_media["fps"]) - VIDEO_FPS) > 0.01:
            raise ValueError("clip FPS drift")
        if int(clip_media["num_frames"]) != int(process["expected_num_frames"]):
            raise ValueError("clip frame-count drift")
        if decoded_frame_count(clip) != int(process["expected_num_frames"]):
            raise ValueError("clip complete decoded frame-count drift")
        require_video_only(clip)
        clip_sha = sha256_file(clip)
        metadata = {**expected, "clip-sha256": clip_sha}
        s3.upload_file(
            str(clip),
            bucket,
            key,
            ExtraArgs={
                "ContentType": "video/mp4",
                "Metadata": metadata,
                "Tagging": AWS_OWNER_TAGGING,
            },
        )
        head = s3.head_object(Bucket=bucket, Key=key)
        validate_existing_head(head, expected)
        if int(head["ContentLength"]) != clip.stat().st_size:
            raise ValueError("Raw clip upload size mismatch")
        if head["Metadata"].get("clip-sha256") != clip_sha:
            raise ValueError("Raw clip upload SHA metadata mismatch")
        return {
            "source_id": candidate["source_id"],
            "uri": candidate["raw_clip_uri"],
            "status": "uploaded",
            "size": int(head["ContentLength"]),
            "sha256": clip_sha,
            "version_id": head.get("VersionId"),
            "etag": head.get("ETag", "").strip('"'),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "manifests" / "selected_manifest_v3.json"
    )
    parser.add_argument("--num-samples", type=int)
    parser.add_argument("--source-ids", nargs="+")
    parser.add_argument("--aws-profile")
    parser.add_argument("--upload-manifest", action="store_true")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.report.exists():
        parser.error("report already exists; choose a new exact path")
    payload = load_manifest(args.manifest)
    selected = select_candidates(
        payload, num_samples=args.num_samples, source_ids=args.source_ids
    )
    if not selected:
        parser.error("selection is empty")
    session = boto3.Session(profile_name=args.aws_profile) if args.aws_profile else boto3.Session()
    s3 = session.client("s3")
    processes = payload["processes"]
    report = {
        "schema": "task289-source-intake/1",
        "manifest_sha256": sha256_file(args.manifest),
        "manifest": upload_manifest(s3, args.manifest) if args.upload_manifest else None,
        "requested_source_ids": [candidate["source_id"] for candidate in selected],
        "objects": [],
    }
    for candidate in selected:
        result = intake_one(s3, candidate, processes[candidate["process_index"]])
        report["objects"].append(result)
        print(json.dumps(result, sort_keys=True), flush=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"report": str(args.report), "object_count": len(report["objects"])}))


if __name__ == "__main__":
    main()
