#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from datetime import datetime, timedelta, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import subprocess
from typing import Any

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError
from PIL import Image


BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_37_crop_growth_intervention_data-pipeline/"
RELEASE_ID = "commons-lima-bean-germination-6d-v1"
VIDEO_RELATIVE_KEY = "commons/lima-bean-germination-6d/Lima_bean_germination_6d.webm"
VIDEO_BYTES = 63282660
VIDEO_SHA256 = "5fd11a86aab49173d4810e3a08d2b8a2f188b714c89a2b793d679b5bb1591cf3"
WIDTH = 1280
HEIGHT = 720
FRAME_COUNT = 3566
RECORDED_SECONDS = 6 * 86400
BASE_TIME = datetime(2000, 1, 1, tzinfo=timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def checksum(value: str) -> str:
    return base64.b64encode(bytes.fromhex(value)).decode("ascii")


def object_record(head: dict[str, Any], relative_key: str) -> dict[str, Any]:
    return {
        "relative_key": relative_key,
        "version_id": head["VersionId"],
        "bytes": head["ContentLength"],
        "sha256": head["Metadata"]["sha256"],
    }


def exact_head(s3: Any, relative_key: str, digest: str, size: int) -> dict[str, Any] | None:
    try:
        head = s3.head_object(Bucket=BUCKET, Key=PREFIX + relative_key, ChecksumMode="ENABLED")
    except ClientError as error:
        if error.response.get("Error", {}).get("Code") in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise
    if (
        head["ContentLength"] != size
        or head.get("Metadata", {}).get("sha256") != digest
        or head.get("ChecksumSHA256") != checksum(digest)
        or not head.get("VersionId")
    ):
        raise ValueError(f"existing Raw object differs: {relative_key}")
    return head


def upload_bytes(
    s3: Any,
    *,
    relative_key: str,
    data: bytes,
    content_type: str,
    metadata: dict[str, str],
) -> dict[str, Any]:
    digest = sha256_bytes(data)
    expected_metadata = {**metadata, "sha256": digest}
    head = exact_head(s3, relative_key, digest, len(data))
    if head is not None:
        if head.get("Metadata") != expected_metadata:
            raise ValueError(f"existing Raw metadata differs: {relative_key}")
        return object_record(head, relative_key)
    encoded = checksum(digest)
    response = s3.put_object(
        Bucket=BUCKET,
        Key=PREFIX + relative_key,
        Body=data,
        ContentLength=len(data),
        ContentType=content_type,
        ChecksumAlgorithm="SHA256",
        ChecksumSHA256=encoded,
        Metadata=expected_metadata,
    )
    if response.get("ChecksumSHA256") != encoded or not response.get("VersionId"):
        raise ValueError(f"Raw upload response incomplete: {relative_key}")
    return {
        "relative_key": relative_key,
        "version_id": response["VersionId"],
        "bytes": len(data),
        "sha256": digest,
    }


def upload_file(s3: Any, path: Path) -> dict[str, Any]:
    if path.stat().st_size != VIDEO_BYTES or sha256_path(path) != VIDEO_SHA256:
        raise ValueError("Lima source-video identity differs")
    expected_metadata = {
        "sha256": VIDEO_SHA256,
        "source-page": "wikimedia-commons",
        "recorded-duration-days": "6",
    }
    head = exact_head(s3, VIDEO_RELATIVE_KEY, VIDEO_SHA256, VIDEO_BYTES)
    if head is not None:
        if head.get("Metadata") != expected_metadata:
            raise ValueError("existing Lima source-video metadata differs")
        return object_record(head, VIDEO_RELATIVE_KEY)
    encoded = checksum(VIDEO_SHA256)
    with path.open("rb") as stream:
        response = s3.put_object(
            Bucket=BUCKET,
            Key=PREFIX + VIDEO_RELATIVE_KEY,
            Body=stream,
            ContentLength=VIDEO_BYTES,
            ContentType="video/webm",
            ChecksumAlgorithm="SHA256",
            ChecksumSHA256=encoded,
            Metadata=expected_metadata,
        )
    if response.get("ChecksumSHA256") != encoded or not response.get("VersionId"):
        raise ValueError("Lima source-video upload response incomplete")
    return {
        "relative_key": VIDEO_RELATIVE_KEY,
        "version_id": response["VersionId"],
        "bytes": VIDEO_BYTES,
        "sha256": VIDEO_SHA256,
    }


def quality(image: Image.Image) -> dict[str, Any]:
    rgb = image.convert("RGB")
    scale = min(128 / rgb.width, 72 / rgb.height)
    width = max(1, round(rgb.width * scale))
    height = max(1, round(rgb.height * scale))
    resized = rgb.resize((width, height), Image.Resampling.BOX).convert("L")
    canvas = Image.new("L", (128, 72), 0)
    canvas.paste(resized, ((128 - width) // 2, (72 - height) // 2))
    pixels = canvas.tobytes()
    count = len(pixels)
    return {
        "decoded_pixel_sha256": sha256_bytes(pixels),
        "mean_luma": round(sum(pixels) / count, 6),
        "black_fraction": round(sum(value <= 16 for value in pixels) / count, 8),
        "white_fraction": round(sum(value >= 250 for value in pixels) / count, 8),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--capacity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--reuse-inventory", type=Path)
    parser.add_argument(
        "--capacity-schema",
        default="task37-lima-bean-real-photo-transition-capacity/1",
    )
    parser.add_argument(
        "--capacity-relative-key",
        default="commons/lima-bean-germination-6d/records/capacity-audit.json",
    )
    parser.add_argument(
        "--source-record-relative-key",
        default="commons/lima-bean-germination-6d/records/source-record.json",
    )
    parser.add_argument(
        "--report-schema",
        default="task37-lima-bean-lossless-frame-ingest/1",
    )
    args = parser.parse_args()
    capacity_data = args.capacity.read_bytes()
    capacity = json.loads(capacity_data)
    if (
        capacity.get("schema") != args.capacity_schema
        or capacity.get("status") != "PASS"
        or capacity.get("selected_pair_count") != 9
        or capacity.get("real_photo_observation_count") != 1216
        or capacity.get("recorded_duration_days") != 6
    ):
        raise ValueError("Lima capacity artifact is incomplete or drifted")
    frame_to_observation: dict[int, int] = {}
    pair_rows = capacity["selected_matching"]
    for pair in pair_rows:
        for frame_indices, observation_range in (
            (pair["input_source_frame_indices"], pair["input_observation_range"]),
            (pair["target_source_frame_indices"], pair["target_observation_range"]),
        ):
            observations = list(range(observation_range[0], observation_range[1] + 1))
            if len(frame_indices) != 24 or len(observations) != 24:
                raise ValueError("Lima pair does not contain 24+24 real-photo observations")
            for frame_index, observation_index in zip(frame_indices, observations, strict=True):
                if frame_index in frame_to_observation or observation_index in frame_to_observation.values():
                    raise ValueError("Lima selected observation is reused")
                frame_to_observation[frame_index] = observation_index
    indices = sorted(frame_to_observation)
    if len(indices) != 9 * 48:
        raise ValueError("Lima selected frame count differs")
    s3 = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(max_pool_connections=args.workers + 4, retries={"mode": "standard", "max_attempts": 10}),
    )
    source_video = upload_file(s3, args.video)
    capacity_object = upload_bytes(
        s3,
        relative_key=args.capacity_relative_key,
        data=capacity_data,
        content_type="application/json",
        metadata={"source-video-sha256": VIDEO_SHA256},
    )
    record_value = {
        "schema": "task37-lima-bean-source-record/1",
        "dataset": "Lima bean germination six-day time lapse",
        "official_url": "https://commons.wikimedia.org/wiki/File:Lima_Bean_Time_Lapse.webm",
        "license": "Creative Commons Attribution 3.0 Unported (CC BY 3.0)",
        "recorded_duration_days": 6,
        "source_stated_photo_count_floor": 1600,
        "recorded_condition": "the recorded germination conditions",
        "source_video": source_video,
        "capacity_audit": capacity_object,
    }
    record_data = (json.dumps(record_value, indent=2, sort_keys=True) + "\n").encode()
    record_object = upload_bytes(
        s3,
        relative_key=args.source_record_relative_key,
        data=record_data,
        content_type="application/json",
        metadata={"source-video-sha256": VIDEO_SHA256},
    )
    reused_by_index: dict[int, dict[str, Any]] = {}
    if args.reuse_inventory is not None:
        inventory = json.loads(args.reuse_inventory.read_text())
        for source in inventory.get("sources", []):
            if source.get("release_id") != RELEASE_ID:
                continue
            for frame in source["input_frames"] + source["target_frames"]:
                reused_by_index.setdefault(frame["source_frame_index"], frame)
    selected_frames = []
    decode_indices = []
    for frame_index in indices:
        existing = reused_by_index.get(frame_index)
        if existing is None:
            decode_indices.append(frame_index)
            continue
        if existing.get("source_observation_index") != frame_to_observation[frame_index]:
            raise ValueError(f"reused Lima observation identity differs: {frame_index}")
        head = s3.head_object(
            Bucket=BUCKET,
            Key=PREFIX + existing["relative_key"],
            VersionId=existing["version_id"],
            ChecksumMode="ENABLED",
        )
        if (
            head.get("VersionId") != existing["version_id"]
            or head.get("ContentLength") != existing["bytes"]
            or head.get("Metadata", {}).get("sha256") != existing["sha256"]
            or head.get("ChecksumSHA256") != checksum(existing["sha256"])
        ):
            raise ValueError(f"reused Lima Raw identity differs: {frame_index}")
        selected_frames.append(deepcopy(existing))
    if not decode_indices:
        raise ValueError("Lima ingest repair did not select any new frames")
    expression = f"between(n\\,{min(decode_indices)}\\,{max(decode_indices)})"
    process = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(args.video),
            "-map", "0:v:0", "-vf", f"select='{expression}'", "-vsync", "0",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        stdout=subprocess.PIPE,
    )
    assert process.stdout is not None
    raw_size = WIDTH * HEIGHT * 3
    futures = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        decoded = 0
        decode_set = set(decode_indices)
        for frame_index in range(min(decode_indices), max(decode_indices) + 1):
            rgb = process.stdout.read(raw_size)
            if len(rgb) != raw_size:
                raise ValueError(f"Lima selected decode ended early: {frame_index}")
            if frame_index not in decode_set:
                continue
            decoded += 1
            decoded_rgb_sha256 = sha256_bytes(rgb)
            image = Image.frombytes("RGB", (WIDTH, HEIGHT), rgb)
            buffer = BytesIO()
            image.save(buffer, format="PNG", optimize=False, compress_level=6)
            png = buffer.getvalue()
            relative_key = f"commons/lima-bean-germination-6d/frames/frame_{frame_index:09d}.png"
            future = executor.submit(
                upload_bytes,
                s3,
                relative_key=relative_key,
                data=png,
                content_type="image/png",
                metadata={
                    "source-video-sha256": VIDEO_SHA256,
                    "source-video-version-id": source_video["version_id"],
                    "source-frame-index": str(frame_index),
                    "source-observation-index": str(frame_to_observation[frame_index]),
                    "decoded-rgb-sha256": decoded_rgb_sha256,
                },
            )
            futures.append((frame_index, frame_to_observation[frame_index], decoded_rgb_sha256, quality(image), future))
            if decoded % 50 == 0 or decoded == len(decode_indices):
                print(f"encoded={decoded}/{len(decode_indices)}", flush=True)
        if process.stdout.read(1):
            raise ValueError("Lima selected decode produced trailing bytes")
        if process.wait() != 0:
            raise ValueError("Lima selected decode failed")
        for done, (frame_index, observation_index, decoded_rgb_sha256, q, future) in enumerate(futures, 1):
            stamp = BASE_TIME + timedelta(seconds=observation_index * RECORDED_SECONDS / 1215)
            selected_frames.append(
                {
                    "release_id": RELEASE_ID,
                    "sequence_id": "commons-lima-bean-6d-fixed-camera",
                    "camera_region": "commons-lima-bean-6d-fixed-camera:full-frame",
                    "archive_member": f"decoded-real-photo-observation-{observation_index:04d}-source-frame-{frame_index:04d}",
                    "capture_order": observation_index,
                    "capture_timestamp": stamp.isoformat(),
                    "source_observation_index": observation_index,
                    "source_frame_index": frame_index,
                    "source_decoded_rgb_sha256": decoded_rgb_sha256,
                    "quality_method": "pillow-box-gray-v1",
                    "width": WIDTH,
                    "height": HEIGHT,
                    "quality": q,
                    **future.result(),
                }
            )
            if done % 50 == 0 or done == len(futures):
                print(f"uploaded={done}/{len(futures)}", flush=True)
    selected_frames.sort(key=lambda row: row["capture_order"])
    if (
        len({row["sha256"] for row in selected_frames}) != len(selected_frames)
        or len({row["quality"]["decoded_pixel_sha256"] for row in selected_frames}) != len(selected_frames)
        or len({row["source_decoded_rgb_sha256"] for row in selected_frames}) != len(selected_frames)
    ):
        raise ValueError("Lima selected frame identity is not globally unique")
    report = {
        "schema": args.report_schema,
        "status": "PASS",
        "release_id": RELEASE_ID,
        "source_video": source_video,
        "source_record": record_object,
        "capacity_audit": capacity_object,
        "decoded_frame_count": FRAME_COUNT,
        "real_photo_observation_count": 1216,
        "selected_frame_count": len(selected_frames),
        "globally_unique_png_sha256_count": len({row["sha256"] for row in selected_frames}),
        "globally_unique_decoded_pixel_sha256_count": len({row["quality"]["decoded_pixel_sha256"] for row in selected_frames}),
        "capture_clock": {
            "basis": "source-stated six-day duration distributed over 1,216 conservative real-photo observations, anchored at 2000-01-01T00:00:00+00:00",
            "source_stated_duration_seconds": RECORDED_SECONDS,
            "real_photo_observation_count": 1216,
        },
        "frames": selected_frames,
    }
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: report[key] for key in (
        "status", "selected_frame_count", "globally_unique_png_sha256_count",
        "globally_unique_decoded_pixel_sha256_count"
    )}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
