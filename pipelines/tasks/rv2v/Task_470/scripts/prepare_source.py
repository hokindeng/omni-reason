#!/usr/bin/env python3
"""Prepare the pinned Task 470 HDF5 only on an Owner-tagged EC2 data worker."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tarfile
import urllib.request
from pathlib import Path

import boto3
import zstandard

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (
    BUCKET,
    OWNER_TAG_VALUE,
    REGION,
    SOURCE_HDF5_BYTES,
    SOURCE_HDF5_SHA256,
    SOURCE_PAYLOAD_BYTES,
    SOURCE_PAYLOAD_KEY,
    SOURCE_PAYLOAD_SHA256,
    SOURCE_PAYLOAD_VERSION_ID,
    SOURCE_REVISION,
)
from src.pipeline.source import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compressed", type=Path, required=True)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default=REGION)
    parser.add_argument(
        "--acknowledge-ec2-only",
        action="store_true",
        help="Required acknowledgement; IMDS and Owner tag are still verified.",
    )
    return parser.parse_args()


def _imds(path: str) -> str:
    token_request = urllib.request.Request(
        "http://169.254.169.254/latest/api/token",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
    )
    with urllib.request.urlopen(token_request, timeout=2) as response:
        token = response.read().decode("utf-8")
    request = urllib.request.Request(
        f"http://169.254.169.254/latest/meta-data/{path}",
        headers={"X-aws-ec2-metadata-token": token},
    )
    with urllib.request.urlopen(request, timeout=2) as response:
        return response.read().decode("utf-8")


def assert_owner_tagged_ec2(*, expected_region: str) -> str:
    try:
        instance_id = _imds("instance-id")
        owner = _imds("tags/instance/Owner")
        task = _imds("tags/instance/Task")
    except Exception as error:
        raise RuntimeError(
            "prepare_source must run on EC2 with IMDSv2 available"
        ) from error
    # The identity-credentials response does not consistently include Region, so
    # use the signed instance identity document for that fact.
    try:
        request = urllib.request.Request(
            "http://169.254.169.254/latest/dynamic/instance-identity/document",
            headers={"X-aws-ec2-metadata-token": _imds_token()},
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            document = json.loads(response.read())
    except Exception as error:
        raise RuntimeError("EC2 instance identity document is unavailable") from error
    if (
        document.get("instanceId") != instance_id
        or document.get("region") != expected_region
    ):
        raise ValueError("EC2 instance identity or region differs")
    if owner != OWNER_TAG_VALUE or task != "Task_470":
        raise ValueError(f"EC2 worker must have Owner={OWNER_TAG_VALUE}")
    return instance_id


def _imds_token() -> str:
    request = urllib.request.Request(
        "http://169.254.169.254/latest/api/token",
        method="PUT",
        headers={"X-aws-ec2-metadata-token-ttl-seconds": "60"},
    )
    with urllib.request.urlopen(request, timeout=2) as response:
        return response.read().decode("utf-8")


def verify_remote(s3) -> None:
    request = {
        "Bucket": BUCKET,
        "Key": SOURCE_PAYLOAD_KEY,
        "VersionId": SOURCE_PAYLOAD_VERSION_ID,
    }
    head = s3.head_object(**request)
    if (
        head.get("VersionId") != SOURCE_PAYLOAD_VERSION_ID
        or head.get("ContentLength") != SOURCE_PAYLOAD_BYTES
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != SOURCE_PAYLOAD_SHA256
    ):
        raise ValueError("version-pinned Task 470 raw object contract differs")
    tags = {
        item["Key"]: item["Value"]
        for item in s3.get_object_tagging(**request).get("TagSet", [])
    }
    expected_tags = {
        "Owner": OWNER_TAG_VALUE,
        "Task": "Task_470",
        "Stage": "Raw",
        "Dataset": "lewm-tworooms",
    }
    if any(tags.get(key) != value for key, value in expected_tags.items()):
        raise ValueError("version-pinned Task 470 raw object tags differ")


def download_versioned(s3, destination: Path) -> str:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        offset = destination.stat().st_size
        if offset > SOURCE_PAYLOAD_BYTES:
            raise ValueError("existing compressed payload is larger than expected")
    else:
        offset = 0
    if offset < SOURCE_PAYLOAD_BYTES:
        request = {
            "Bucket": BUCKET,
            "Key": SOURCE_PAYLOAD_KEY,
            "VersionId": SOURCE_PAYLOAD_VERSION_ID,
        }
        if offset:
            request["Range"] = f"bytes={offset}-"
        response = s3.get_object(**request)
        if response.get("VersionId") != SOURCE_PAYLOAD_VERSION_ID:
            raise ValueError("S3 GET returned a different raw object version")
        mode = "ab" if offset else "xb"
        body = response["Body"]
        try:
            with destination.open(mode) as output:
                while chunk := body.read(8 * 1024 * 1024):
                    output.write(chunk)
                output.flush()
                os.fsync(output.fileno())
        finally:
            body.close()
    if destination.stat().st_size != SOURCE_PAYLOAD_BYTES:
        raise ValueError("downloaded compressed payload byte count differs")
    observed = sha256_file(destination)
    if observed != SOURCE_PAYLOAD_SHA256:
        raise ValueError("downloaded compressed payload SHA-256 differs")
    return observed


def decompress_create_only(source: Path, destination: Path) -> str:
    if destination.exists():
        if destination.stat().st_size != SOURCE_HDF5_BYTES:
            raise ValueError("existing HDF5 byte count differs")
        observed = sha256_file(destination)
        if observed != SOURCE_HDF5_SHA256:
            raise ValueError("existing HDF5 SHA-256 differs")
        return observed
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    if partial.exists():
        raise FileExistsError(f"refusing to overwrite partial HDF5: {partial}")
    decompressor = zstandard.ZstdDecompressor()
    with source.open("rb") as compressed, partial.open("xb") as output:
        with decompressor.stream_reader(compressed) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as archive:
                member = archive.next()
                if (
                    member is None
                    or member.name != "tworoom.h5"
                    or not member.isfile()
                    or member.size != SOURCE_HDF5_BYTES
                ):
                    raise ValueError("Task 470 archive member contract differs")
                extracted = archive.extractfile(member)
                if extracted is None:
                    raise ValueError("Task 470 HDF5 archive member is unreadable")
                digest = hashlib.sha256()
                total = 0
                while chunk := extracted.read(8 * 1024 * 1024):
                    output.write(chunk)
                    digest.update(chunk)
                    total += len(chunk)
                if archive.next() is not None:
                    raise ValueError("Task 470 archive contains an extra member")
        output.flush()
        os.fsync(output.fileno())
    if total != SOURCE_HDF5_BYTES:
        raise ValueError("decompressed HDF5 byte count differs")
    if digest.hexdigest() != SOURCE_HDF5_SHA256:
        raise ValueError("decompressed HDF5 SHA-256 differs")
    partial.rename(destination)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if not args.acknowledge_ec2_only:
        raise ValueError("--acknowledge-ec2-only is required")
    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    s3 = session.client("s3")
    instance_id = assert_owner_tagged_ec2(expected_region=args.region)
    verify_remote(s3)
    compressed_sha = download_versioned(s3, args.compressed.resolve())
    hdf5_sha = decompress_create_only(args.compressed.resolve(), args.hdf5.resolve())
    provenance = {
        "schema_version": "task470-source-provenance/1",
        "source_revision": SOURCE_REVISION,
        "payload_version_id": SOURCE_PAYLOAD_VERSION_ID,
        "payload_bytes": SOURCE_PAYLOAD_BYTES,
        "payload_sha256": compressed_sha,
        "hdf5_bytes": SOURCE_HDF5_BYTES,
        "hdf5_sha256": hdf5_sha,
        "prepared_on_instance_id": instance_id,
        "region": args.region,
        "owner": OWNER_TAG_VALUE,
    }
    action = "created"
    if args.provenance.exists():
        observed = json.loads(args.provenance.read_text(encoding="utf-8"))
        stable_fields = (
            "schema_version",
            "source_revision",
            "payload_version_id",
            "payload_bytes",
            "payload_sha256",
            "hdf5_bytes",
            "hdf5_sha256",
            "region",
            "owner",
        )
        if any(observed.get(key) != provenance[key] for key in stable_fields):
            raise ValueError("existing source provenance differs")
        action = "verified-existing"
    else:
        args.provenance.parent.mkdir(parents=True, exist_ok=True)
        with args.provenance.open("x", encoding="utf-8") as handle:
            json.dump(provenance, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(
        json.dumps(
            {
                "status": "PASS",
                "hdf5_bytes": SOURCE_HDF5_BYTES,
                "hdf5_sha256": hdf5_sha,
                "provenance": str(args.provenance.resolve()),
                "action": action,
                "local_machine_raw_download": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
