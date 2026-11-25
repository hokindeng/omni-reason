#!/usr/bin/env python3
"""Build three traceable Task 70 DeepStab demo pairs from the raw S3 ZIP."""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tempfile
import zipfile
from pathlib import Path

import boto3


BUCKET = "__OMNI_TV2V_BUCKET__"
KEY = "raw/taxonomy/Task_15_video_element_editing/DeepStab/data.zip"
PAIR_IDS = (2, 3, 4)
CLIP_SECONDS = 6
# Migration-only relocation adjustment: preserve the historical workspace output root.
ROOT = Path(__file__).resolve().parents[7]
OUTPUT = ROOT / "tools/html-server/pages/task70-demo-media"


class S3RangeFile(io.RawIOBase):
    def __init__(self, client, size: int):
        self.client = client
        self.size = size
        self.position = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.position = offset
        elif whence == io.SEEK_CUR:
            self.position += offset
        elif whence == io.SEEK_END:
            self.position = self.size + offset
        return self.position

    def read(self, length=-1):
        if self.position >= self.size:
            return b""
        end = self.size - 1 if length < 0 else min(self.size - 1, self.position + length - 1)
        payload = self.client.get_object(
            Bucket=BUCKET, Key=KEY, Range=f"bytes={self.position}-{end}"
        )["Body"].read()
        self.position += len(payload)
        return payload


def run(*args: str) -> None:
    subprocess.run(args, check=True)


def probe(path: Path) -> dict:
    payload = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=codec_name,width,height,pix_fmt,avg_frame_rate,nb_frames:format=duration",
            "-of", "json", str(path),
        ],
        text=True,
    )
    return json.loads(payload)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    s3 = boto3.client("s3", region_name="us-east-2")
    head = s3.head_object(Bucket=BUCKET, Key=KEY)
    manifest = {
        "task": "Task_70_video_stabilization",
        "demo_contract": "publisher-native unstable INPUT -> publisher-native stable TARGET",
        "source": {
            "dataset": "DeepStab",
            "s3_bucket": BUCKET,
            "s3_key": KEY,
            "archive_bytes": head["ContentLength"],
            "archive_etag": head["ETag"].strip('"'),
            "raw_storage_note": "Cross-referenced from the historical Task_15 raw prefix; no duplicate raw copy.",
        },
        "presentation_transform": {
            "operation": "first six seconds, H.264/yuv420p display transcode, muted",
            "command_template": "ffmpeg -i SOURCE -t 6 -an -c:v libx264 -pix_fmt yuv420p -crf 22 -movflags +faststart OUTPUT",
        },
        "samples": [],
    }
    remote = S3RangeFile(s3, head["ContentLength"])
    with zipfile.ZipFile(remote) as archive, tempfile.TemporaryDirectory() as tmpdir:
        temp = Path(tmpdir)
        for pair_id in PAIR_IDS:
            record = {"sample_id": f"task70_demo_{pair_id:02d}", "source_pairing_key": str(pair_id)}
            for role, native_role in (("input", "unstable"), ("target", "stable")):
                member = f"data/datas/Regular/{native_role}/{pair_id}.avi"
                source = temp / f"{native_role}_{pair_id}.avi"
                source.write_bytes(archive.read(member))
                destination = OUTPUT / f"task70_demo_{pair_id:02d}_{role}.mp4"
                run(
                    "ffmpeg", "-y", "-v", "error", "-i", str(source),
                    "-t", str(CLIP_SECONDS), "-an", "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "22", "-movflags", "+faststart",
                    str(destination),
                )
                record[role] = {
                    "native_member": member,
                    "native_bytes": source.stat().st_size,
                    "display_path": destination.relative_to(ROOT / "tools/html-server/pages").as_posix(),
                    "display_bytes": destination.stat().st_size,
                    "display_sha256": sha256(destination),
                    "probe": probe(destination),
                }
            manifest["samples"].append(record)
    manifest_path = OUTPUT / "task70_demo_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(manifest_path)


if __name__ == "__main__":
    main()
