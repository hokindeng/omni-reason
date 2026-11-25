"""Decode real RoboMIND mobile trajectories to versioned Task674 Raw MP4s in cloud."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import boto3
import cv2
import h5py
import numpy as np
from botocore.exceptions import ClientError


BUCKET = "__OMNI_TV2V_BUCKET__"
DESTINATION = "raw/taxonomy/Task_674_robot_manipulation_local_temporal_corruption_restoration_data-pipeline/robomind2-agilex-mobile"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def readback(s3, key: str, version: str, expected: str) -> None:
    digest = hashlib.sha256()
    body = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)["Body"]
    for chunk in body.iter_chunks(chunk_size=4 * 1024 * 1024):
        digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError("derived RoboMIND Raw S3 readback failed: " + key)


def ingest(row: dict, cache: Path) -> dict:
    s3 = boto3.client("s3", region_name="us-east-2")
    key = row["video_key"]
    head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=row["version_id"])
    if head["ContentLength"] != row["bytes"] or head["ETag"].strip('"') != row["etag"]:
        raise ValueError("RoboMIND HDF5 Raw metadata drift: " + key)
    label = hashlib.sha256(key.encode()).hexdigest()[:20]
    source = cache / f"{label}.hdf5"
    output = cache / f"{label}.mp4"
    if not source.exists() or source.stat().st_size != row["bytes"]:
        temp = source.with_suffix(".download")
        if temp.exists():
            temp.unlink()
        body = s3.get_object(Bucket=BUCKET, Key=key, VersionId=row["version_id"])["Body"]
        with temp.open("wb") as out:
            for chunk in body.iter_chunks(chunk_size=4 * 1024 * 1024):
                out.write(chunk)
        if temp.stat().st_size != row["bytes"]:
            temp.unlink()
            raise ValueError("incomplete cloud RoboMIND HDF5 read: " + key)
        temp.replace(source)
    source_sha256 = file_sha256(source)
    with h5py.File(source, "r") as h5:
        status = h5["metadata"].attrs["data_type"]
        if isinstance(status, bytes):
            status = status.decode()
        if str(status).lower() != "real":
            raise ValueError("simulated or unknown RoboMIND source: " + key)
        frames = h5["camera_observations/color_images/camera_front"]
        count = len(frames)
        if count < 360:
            raise ValueError("RoboMIND source shorter than one six-second window: " + key)
        timestamps = h5["camera_observations/timestamp"]
        if len(timestamps) != count or any(int(timestamps[i]) > int(timestamps[i + 1]) for i in range(count - 1)):
            raise ValueError("RoboMIND camera timestamps invalid: " + key)
        if not output.exists():
            command = [
                "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                "-s", "640x480", "-r", "60", "-i", "-", "-an", "-c:v", "libx264",
                "-preset", "fast", "-crf", "18", "-threads", "2", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(output),
            ]
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
                assert process.stdin is not None and process.stderr is not None
                for index in range(count):
                    image = cv2.imdecode(np.frombuffer(frames[index], dtype=np.uint8), cv2.IMREAD_COLOR)
                    if image is None or image.shape != (480, 640, 3):
                        raise ValueError("invalid RoboMIND JPEG frame: " + key)
                    process.stdin.write(image.tobytes())
                process.stdin.close()
                error = process.stderr.read()
                if process.wait() != 0:
                    raise subprocess.CalledProcessError(process.returncode, command, stderr=error)
        probe = json.loads(subprocess.check_output([
            "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(output),
        ], text=True))["streams"][0]
        if (probe["width"], probe["height"], probe["avg_frame_rate"], int(probe["nb_frames"])) != (640, 480, "60/1", count):
            raise ValueError("RoboMIND derived MP4 media audit failed: " + key)
        video_sha256 = file_sha256(output)
        output_key = f"{DESTINATION}/sha256-{source_sha256}/{row['task_name']}/{row['episode_id']}/camera_front.mp4"
        try:
            existing = s3.head_object(Bucket=BUCKET, Key=output_key)
        except ClientError as error:
            if error.response["Error"]["Code"] not in ("404", "NoSuchKey", "NotFound"):
                raise
            existing = None
        if existing is None:
            with output.open("rb") as stream:
                s3.put_object(Bucket=BUCKET, Key=output_key, Body=stream, IfNoneMatch="*", ContentType="video/mp4", Metadata={"source-hdf5-sha256":source_sha256,"source-hdf5-version":row["version_id"],"video-sha256":video_sha256,"source-data-type":"real"})
        published = s3.head_object(Bucket=BUCKET, Key=output_key)
        if published["ContentLength"] != output.stat().st_size or published["Metadata"].get("video-sha256") != video_sha256:
            raise ValueError("RoboMIND derived Raw S3 collision: " + output_key)
        readback(s3, output_key, published["VersionId"], video_sha256)
        source_id = row["task_name"] + ":" + row["episode_id"] + ":camera_front"
        split = "val" if hashlib.sha256(source_id.encode()).digest()[0] % 5 == 0 else "train"
        return {
            "dataset": "RoboMIND 2.0",
            "source_id": source_id,
            "family": row["task_name"],
            "camera_role": "camera_front",
            "split": split,
            "source_scope": "real AgileX mobile success trajectory, selected task coverage",
            "source_hdf5_key": key,
            "source_hdf5_version_id": row["version_id"],
            "source_hdf5_sha256": source_sha256,
            "source_hdf5_bytes": row["bytes"],
            "source_timestamp_first": int(timestamps[0]),
            "source_timestamp_last": int(timestamps[-1]),
            "source_video_cadence_note": "encoded at 60 FPS from chronologically ordered HDF5 camera frames; source timestamps have whole-second precision",
            "source_frame_count": count,
            "source_fps": 60,
            "source_width": 640,
            "source_height": 480,
            "video_key": output_key,
            "video_version_id": published["VersionId"],
            "video_sha256": video_sha256,
            "video_bytes": published["ContentLength"],
            "video_etag": published["ETag"].strip('"'),
            "window_starts": list(range(0, count - 359, 360)),
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan-key", required=True)
    parser.add_argument("--plan-version", required=True)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    s3 = boto3.client("s3", region_name="us-east-2")
    raw = s3.get_object(Bucket=BUCKET, Key=args.plan_key, VersionId=args.plan_version)["Body"].read()
    if hashlib.sha256(raw).hexdigest() != args.plan_sha256:
        raise ValueError("cloud RoboMIND selection plan hash mismatch")
    plan = json.loads(raw)
    args.cache.mkdir(parents=True, exist_ok=True)
    rows, errors = [], []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(ingest, row, args.cache): row["video_key"] for row in plan}
        for future in as_completed(futures):
            try:
                rows.append(future.result())
            except Exception as error:
                errors.append({"key": futures[future], "error": str(error)})
    rows.sort(key=lambda row: row["source_id"])
    report = {"schema": "task674-robomind-ingest/1", "plan_sha256": args.plan_sha256, "sources": rows, "errors": errors}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, separators=(",", ":")) + "\n", encoding="utf-8")
    print(json.dumps({"sources":len(rows),"errors":len(errors),"windows":sum(len(row["window_starts"]) for row in rows),"report":str(args.report)}))
    if errors:
        raise ValueError("some RoboMIND source ingests failed; inspect cloud report")


if __name__ == "__main__":
    main()
