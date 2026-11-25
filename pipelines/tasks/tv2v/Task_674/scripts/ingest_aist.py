"""Extract AIST cam_high JPEG frames to exact-version Task674 Raw MP4s in cloud."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import subprocess
from pathlib import Path

import boto3
import cv2
import h5py
from botocore.exceptions import ClientError


BUCKET = "__OMNI_TV2V_BUCKET__"
ARCHIVE_SHA256 = "32babef1c717cb816573e7a7bb6ca368ff93bc9e330de58fa9eb91ffcb9d57bd"
ARCHIVE_VERSION = "9xt4t33BH6J47qG22YEfQHnY_R3OunvZ"
PREFIX = (
    "raw/taxonomy/Task_674_robot_manipulation_local_temporal_corruption_restoration_data-pipeline/"
    f"aist-bimanual/insert_wire_metal_fitting/sha256-{ARCHIVE_SHA256}"
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode_episode(source: Path, output: Path) -> tuple[int, int]:
    with h5py.File(source, "r") as episode:
        if int(episode.attrs["frame_rate"]) != 50 or str(episode.attrs["sim"]) != "False":
            raise ValueError(f"unexpected source timing or simulated status: {source}")
        frames = episode["observations/images/cam_high"]
        count = len(frames)
        if count < 300:
            raise ValueError(f"episode shorter than one six-second window: {source}")
        args = [
            "ffmpeg", "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
            "-s", "640x480", "-r", "50", "-i", "-", "-an", "-c:v", "libx264",
            "-preset", "fast", "-crf", "18", "-threads", "4", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(output),
        ]
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE) as process:
            assert process.stdin is not None and process.stderr is not None
            for index in range(count):
                image = cv2.imdecode(frames[index], cv2.IMREAD_COLOR)
                if image is None or image.shape != (480, 640, 3):
                    raise ValueError(f"invalid JPEG frame {index}: {source}")
                process.stdin.write(image.tobytes())
            process.stdin.close()
            errors = process.stderr.read()
            if process.wait() != 0:
                raise subprocess.CalledProcessError(process.returncode, args, stderr=errors)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames", "-of", "json", str(output),
    ]))["streams"][0]
    if (probe["width"], probe["height"], probe["avg_frame_rate"], int(probe["nb_frames"])) != (640, 480, "50/1", count):
        raise ValueError(f"encoded MP4 timing mismatch: {source}")
    return count, output.stat().st_size


def readback_sha256(s3, key: str, version: str) -> tuple[int, str]:
    response = s3.get_object(Bucket=BUCKET, Key=key, VersionId=version)
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: response["Body"].read(8 * 1024 * 1024), b""):
        digest.update(block)
        size += len(block)
    return size, digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extracted-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name="us-east-2")
    sources = sorted(args.extracted_root.glob("episode_*.hdf5"), key=lambda p: int(p.stem.split("_")[-1]))
    if len(sources) != 30:
        raise ValueError("expected 30 episodes in the official task archive")
    for source in sources:
        number = int(source.stem.split("_")[-1])
        output = args.output_root / f"episode_{number:02d}.mp4"
        if not output.exists():
            temporary = output.with_suffix(".part.mp4")
            frames, size = encode_episode(source, temporary)
            temporary.replace(output)
        else:
            probe = json.loads(subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                "stream=nb_frames", "-of", "json", str(output),
            ]))["streams"][0]
            frames, size = int(probe["nb_frames"]), output.stat().st_size
        video_sha = sha256_file(output)
        hdf5_sha = sha256_file(source)
        key = f"{PREFIX}/cam_high/episode_{number:02d}.mp4"
        metadata = {"source-archive-sha256": ARCHIVE_SHA256, "hdf5-sha256": hdf5_sha, "video-sha256": video_sha}
        try:
            head = s3.head_object(Bucket=BUCKET, Key=key)
        except ClientError as exc:
            if exc.response["ResponseMetadata"]["HTTPStatusCode"] != 404:
                raise
            with output.open("rb") as stream:
                put = s3.put_object(
                    Bucket=BUCKET, Key=key, Body=stream, ContentLength=size,
                    ContentType="video/mp4", Metadata=metadata, IfNoneMatch="*",
                    ChecksumSHA256=base64.b64encode(bytes.fromhex(video_sha)).decode(),
                )
            version = put["VersionId"]
        else:
            if head["ContentLength"] != size or head["Metadata"] != metadata:
                raise ValueError(f"existing Raw video collision: {key}")
            version = head["VersionId"]
        readback_bytes, readback_sha = readback_sha256(s3, key, version)
        if readback_bytes != size or readback_sha != video_sha:
            raise ValueError(f"Raw video readback mismatch: {key}")
        head = s3.head_object(Bucket=BUCKET, Key=key, VersionId=version)
        print(json.dumps({
            "dataset": "AIST Bimanual", "source_id": f"insert_wire_metal_fitting:episode_{number}:cam_high",
            "camera_role": "cam_high", "source_archive_sha256": ARCHIVE_SHA256,
            "source_archive_version_id": ARCHIVE_VERSION,
            "source_hdf5_member": f"insert_wire_metal_fitting/episode_{number}.hdf5",
            "source_hdf5_sha256": hdf5_sha, "source_fps": 50, "source_width": 640,
            "source_height": 480, "source_frame_count": frames,
            "video_key": key, "video_version_id": version, "video_sha256": video_sha,
            "video_bytes": size, "video_etag": head["ETag"].strip('"'),
        }), flush=True)


if __name__ == "__main__":
    main()
