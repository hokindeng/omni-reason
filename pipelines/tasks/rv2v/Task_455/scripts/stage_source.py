#!/usr/bin/env python3
"""Stream the exact versioned Raw archive to its HDF5 member without saving the archive."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
from pathlib import Path

import boto3
import zstandard


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    RAW_ARCHIVE_BYTES,
    RAW_ARCHIVE_ETAG,
    RAW_ARCHIVE_SHA256,
    RAW_BUCKET,
    RAW_KEY,
    RAW_MEMBER,
    RAW_MEMBER_BYTES,
    RAW_MEMBER_SHA256,
    RAW_S3_URI,
    RAW_VERSION_ID,
    TASK_ID,
)


class HashingReader:
    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        payload = self.source.read(size)
        if payload:
            self.digest.update(payload)
            self.bytes_read += len(payload)
        return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_new_json(path: Path, value: dict) -> None:
    payload = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        written = 0
        while written < len(payload):
            count = os.write(descriptor, payload[written:])
            if count <= 0:
                raise OSError("short write while creating source-stage manifest")
            written += count
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def verify_existing(output_root: Path) -> dict | None:
    destination = output_root / RAW_MEMBER
    manifest_path = output_root / "source-stage-v1.json"
    if not destination.exists() and not manifest_path.exists():
        return None
    if not destination.is_file() or not manifest_path.is_file():
        raise ValueError("partial existing staged source fails closed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    fixed = {
        "schema_version": "task455-source-stage/1",
        "raw_uri": RAW_S3_URI,
        "raw_version_id": RAW_VERSION_ID,
        "raw_archive_bytes": RAW_ARCHIVE_BYTES,
        "raw_archive_sha256": RAW_ARCHIVE_SHA256,
        "s3_etag": RAW_ARCHIVE_ETAG,
        "s3_server_side_encryption": "AES256",
        "member": RAW_MEMBER,
        "member_bytes": RAW_MEMBER_BYTES,
        "member_sha256": RAW_MEMBER_SHA256,
    }
    if any(manifest.get(key) != value for key, value in fixed.items()):
        raise ValueError(
            "existing source-stage manifest does not match fixed Raw identity"
        )
    if destination.stat().st_size != RAW_MEMBER_BYTES:
        raise ValueError("existing staged HDF5 has the wrong byte size")
    if sha256_file(destination) != RAW_MEMBER_SHA256:
        raise ValueError("existing staged HDF5 fails exact SHA-256 verification")
    return manifest


def stage(output_root: Path) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    existing = verify_existing(output_root)
    if existing is not None:
        return existing
    destination = output_root / RAW_MEMBER
    partial = output_root / f".{RAW_MEMBER}.partial"
    if partial.exists():
        raise ValueError(
            f"stale partial source must be inspected before retry: {partial}"
        )
    client = boto3.client("s3", region_name="us-east-2")
    response = client.get_object(
        Bucket=RAW_BUCKET, Key=RAW_KEY, VersionId=RAW_VERSION_ID
    )
    if int(response["ContentLength"]) != RAW_ARCHIVE_BYTES:
        raise ValueError("S3 Raw ContentLength differs from the fixed archive identity")
    if response.get("VersionId") != RAW_VERSION_ID:
        raise ValueError("S3 returned a different Raw VersionId")
    if str(response.get("ETag") or "").strip('"') != RAW_ARCHIVE_ETAG:
        raise ValueError("S3 Raw ETag differs from the fixed archive identity")
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError("S3 Raw archive is not AES256 encrypted")
    tags = client.get_object_tagging(
        Bucket=RAW_BUCKET, Key=RAW_KEY, VersionId=RAW_VERSION_ID
    )
    if {item["Key"]: item["Value"] for item in tags.get("TagSet", [])} != {
        "Owner": "task-owner",
        "Task": TASK_ID,
        "Stage": "Raw",
    }:
        raise ValueError("S3 Raw archive tags differ from the exact task contract")
    compressed = HashingReader(response["Body"])
    member_digest = hashlib.sha256()
    observed_members: list[str] = []
    try:
        decompressor = zstandard.ZstdDecompressor().stream_reader(compressed)
        with tarfile.open(fileobj=decompressor, mode="r|") as archive:
            for member in archive:
                observed_members.append(member.name)
                if member.name != RAW_MEMBER or not member.isfile():
                    raise ValueError(f"unexpected archive member: {member.name}")
                if member.size != RAW_MEMBER_BYTES:
                    raise ValueError(
                        "HDF5 tar member size differs from the fixed identity"
                    )
                source = archive.extractfile(member)
                if source is None:
                    raise ValueError("cannot open the fixed HDF5 tar member")
                with partial.open("xb") as target:
                    while True:
                        block = source.read(16 * 1024 * 1024)
                        if not block:
                            break
                        target.write(block)
                        member_digest.update(block)
                    target.flush()
                    os.fsync(target.fileno())
        while decompressor.read(16 * 1024 * 1024):
            pass
        decompressor.close()
        response["Body"].close()
        if observed_members != [RAW_MEMBER]:
            raise ValueError("Raw archive must contain exactly the fixed HDF5 member")
        if compressed.bytes_read != RAW_ARCHIVE_BYTES:
            raise ValueError("streamed Raw byte count differs from ContentLength")
        if compressed.digest.hexdigest() != RAW_ARCHIVE_SHA256:
            raise ValueError("streamed Raw archive SHA-256 mismatch")
        if partial.stat().st_size != RAW_MEMBER_BYTES:
            raise ValueError("extracted HDF5 byte count mismatch")
        if member_digest.hexdigest() != RAW_MEMBER_SHA256:
            raise ValueError("extracted HDF5 SHA-256 mismatch")
        partial.rename(destination)
        os.chmod(destination, 0o600)
        manifest = {
            "schema_version": "task455-source-stage/1",
            "raw_uri": RAW_S3_URI,
            "raw_version_id": RAW_VERSION_ID,
            "raw_archive_bytes": RAW_ARCHIVE_BYTES,
            "raw_archive_sha256": RAW_ARCHIVE_SHA256,
            "member": RAW_MEMBER,
            "member_bytes": RAW_MEMBER_BYTES,
            "member_sha256": RAW_MEMBER_SHA256,
            "s3_etag": RAW_ARCHIVE_ETAG,
            "s3_server_side_encryption": "AES256",
        }
        _write_new_json(output_root / "source-stage-v1.json", manifest)
        return manifest
    except BaseException:
        if partial.exists():
            partial.unlink()
        raise


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    manifest = stage(args.output_root.resolve())
    print(json.dumps(manifest, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
