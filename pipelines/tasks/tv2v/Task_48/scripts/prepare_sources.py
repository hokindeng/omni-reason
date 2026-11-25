#!/usr/bin/env python3
"""Download verified Task 48 Raw objects and safely extract required members."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import stat
import time
import zipfile
from pathlib import Path

import boto3
from botocore.config import Config


BUCKET = "__OMNI_TV2V_BUCKET__"
REHAB_PREFIX = "raw/taxonomy/Task_48_rehabilitation_action_assessment/rehab24-6/"
EXECCHECK_KEY = "raw/taxonomy/Task_48_rehabilitation_action_assessment/execheck/execheck_release.zip"
REHAB_MD5 = {
    "Segmentation.csv": "90b8fbd7445dd050bf27b17126c78fbe",
    "Segmentation.txt": "5f2a5b886c6f794f03e1a8f642738c86",
    "2d_joints.zip": "dbfbc09d3f087482abc3f6c23bcf48bd",
    "3d_markers.zip": "1c84d3729af71351f5ab44965c989713",
    "2d_markers.zip": "bbac9590be26025cd4a3d8e8bd0adc45",
    "3d_joints.zip": "c75ae3fc13fcf16d7f4ca36b93849c74",
    "videos.zip": "ed183a245a1b171638e422f7a288e5a8",
    "joints_names.txt": "3f04a37cce43086b1ea1fa49f1e4514f",
    "marker_names.txt": "40d7171ee72d44f40dfe54f941f0e083",
}
REHAB_REQUIRED = ("Segmentation.csv", "3d_joints.zip", "videos.zip")
EXECCHECK_BYTES = 48_217_759_394
EXECCHECK_SHA256 = "8cfa4d23d97c0a182e5dfb25bb4af8d29db166f56c6573f0698c0b1b56a0f2b6"
RANGE_CHUNK_BYTES = 2 * 1024 * 1024
RANGE_READ_ATTEMPTS = 8


class S3RangeReader(io.RawIOBase):
    """Small seekable S3 facade used by zipfile for version-bound range reads."""

    def __init__(self, client, bucket: str, key: str, size: int, version_id: str):
        self.client, self.bucket, self.key = client, bucket, key
        self.size, self.version_id, self.position = size, version_id, 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else self.size + offset
        if position < 0:
            raise ValueError("negative seek")
        self.position = min(position, self.size)
        return self.position

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        requested = self.size - self.position if size is None or size < 0 else size
        end = min(self.size, self.position + requested, self.position + RANGE_CHUNK_BYTES)
        expected = end - self.position
        for attempt in range(RANGE_READ_ATTEMPTS):
            body = None
            try:
                response = self.client.get_object(
                    Bucket=self.bucket, Key=self.key, VersionId=self.version_id,
                    Range=f"bytes={self.position}-{end - 1}",
                )
                body = response["Body"]
                payload = body.read()
                if len(payload) != expected:
                    raise IOError(f"short S3 range read: expected {expected}, got {len(payload)}")
                self.position += len(payload)
                return payload
            except Exception:
                if attempt + 1 == RANGE_READ_ATTEMPTS:
                    raise
                time.sleep(min(2 ** attempt, 8))
            finally:
                if body is not None:
                    body.close()
        raise AssertionError("unreachable")


def digest(path: Path, algorithm: str) -> str:
    value = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def safe_extract(archive: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=False)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as source:
        for member in source.infolist():
            # The official ExeCheck archive contains one harmless root-directory
            # marker named exactly "/"; no other absolute member is accepted.
            if member.filename == "/":
                continue
            target = (destination / member.filename).resolve()
            if root not in target.parents and target != root:
                raise ValueError(f"unsafe archive member: {member.filename}")
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"archive symlink is not allowed: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as input_handle, target.open("xb") as output_handle:
                for block in iter(lambda: input_handle.read(8 * 1024 * 1024), b""):
                    output_handle.write(block)


def extract_validation_members(client, destination: Path, candidate_ids: set[str]) -> dict:
    head = client.head_object(Bucket=BUCKET, Key=EXECCHECK_KEY)
    if head["ContentLength"] != EXECCHECK_BYTES:
        raise ValueError("ExeCheck archive byte-size mismatch")
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError("ExeCheck archive must be version-bound")
    destination.mkdir(parents=True, exist_ok=False)
    reader = S3RangeReader(client, BUCKET, EXECCHECK_KEY, EXECCHECK_BYTES, version_id)
    selected, declared_bytes = [], 0
    with zipfile.ZipFile(reader) as source:
        for member in source.infolist():
            name = member.filename
            include = name == "processing_scripts/RepSeg.csv" or name.endswith("_sdk.json")
            match = re.fullmatch(r"raw_data/(p[0-6])/([a-z_]+)_(correct|incorrect)\.mkv", name)
            if match:
                subject, exercise = match.group(1), match.group(2)
                include = any(item.startswith(f"{exercise}__{subject}__") for item in candidate_ids)
            if not include:
                continue
            target = (destination / name).resolve()
            root = destination.resolve()
            if root not in target.parents or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"unsafe archive member: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.open(member) as input_handle, target.open("xb") as output_handle:
                for block in iter(lambda: input_handle.read(8 * 1024 * 1024), b""):
                    output_handle.write(block)
            selected.append({"member": name, "bytes": member.file_size, "crc32": f"{member.CRC:08x}"})
            declared_bytes += member.file_size
    expected_pose = 140
    if sum(item["member"].endswith("_sdk.json") for item in selected) != expected_pose:
        raise ValueError("Validation extraction did not include all 140 pose JSON files")
    return {"version_id": version_id, "selected_members": selected,
            "selected_member_count": len(selected), "selected_declared_bytes": declared_bytes}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output_root", type=Path)
    parser.add_argument("--profile")
    parser.add_argument("--execheck-validation-ids",
                        help="comma-separated eligible IDs; range-extract all pose plus only their MKV files")
    args = parser.parse_args()
    root = args.output_root.resolve()
    if root.exists():
        raise FileExistsError(f"refusing to overwrite source root: {root}")
    downloads, extracted = root / "downloads", root / "extracted"
    downloads.mkdir(parents=True)
    extracted.mkdir()
    session = boto3.Session(profile_name=args.profile) if args.profile else boto3.Session()
    s3 = session.client(
        "s3",
        config=Config(
            connect_timeout=30,
            read_timeout=180,
            retries={"max_attempts": 10, "mode": "standard"},
            max_pool_connections=4,
        ),
    )

    verified = []
    for name in REHAB_REQUIRED:
        expected_md5 = REHAB_MD5[name]
        path = downloads / name
        s3.download_file(BUCKET, REHAB_PREFIX + name, str(path))
        actual = digest(path, "md5")
        if actual != expected_md5:
            raise ValueError(f"REHAB MD5 mismatch for {name}: {actual}")
        verified.append({"key": REHAB_PREFIX + name, "bytes": path.stat().st_size, "md5": actual})

    safe_extract(downloads / "videos.zip", extracted / "rehab_videos")
    safe_extract(downloads / "3d_joints.zip", extracted / "rehab_3d_joints")
    if args.execheck_validation_ids:
        candidate_ids = {item.strip() for item in args.execheck_validation_ids.split(",") if item.strip()}
        execheck_extraction = extract_validation_members(s3, extracted / "execheck", candidate_ids)
        execheck_extraction["mode"] = "validation-range-read"
    else:
        execheck_archive = downloads / "execheck_release.zip"
        s3.download_file(BUCKET, EXECCHECK_KEY, str(execheck_archive))
        if execheck_archive.stat().st_size != EXECCHECK_BYTES:
            raise ValueError("ExeCheck archive byte-size mismatch")
        execheck_sha = digest(execheck_archive, "sha256")
        if execheck_sha != EXECCHECK_SHA256:
            raise ValueError(f"ExeCheck SHA-256 mismatch: {execheck_sha}")
        safe_extract(execheck_archive, extracted / "execheck")
        execheck_extraction = {"mode": "full-download", "version_id": s3.head_object(Bucket=BUCKET, Key=EXECCHECK_KEY).get("VersionId")}
    manifest = {
        "schema": "task48-source-preparation/1", "bucket": BUCKET,
        "rehab_verified": verified,
        "execheck": {"key": EXECCHECK_KEY, "bytes": EXECCHECK_BYTES,
                     "previous_full_readback_sha256": EXECCHECK_SHA256, **execheck_extraction},
        "paths": {"segmentation": str(downloads / "Segmentation.csv"),
                  "rehab_video_root": str(extracted / "rehab_videos"),
                  "rehab_pose_root": str(extracted / "rehab_3d_joints"),
                  "execheck_root": str(extracted / "execheck")},
    }
    (root / "source_preparation_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
