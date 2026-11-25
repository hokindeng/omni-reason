#!/usr/bin/env python3
"""Download the pinned release and create-only publish its five archives to Raw."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    ARCHIVES, RAW_ARCHIVE_BYTES, SOURCE_RELEASE_DIRECTORY, SOURCE_REVISION, TASK_ID,
)
from src.pipeline.sources import sha256_file

BUCKET = "__OMNI_TV2V_BUCKET__"
PREFIX = "raw/taxonomy/Task_329_sliding_friction_coefficient_visualization_data-pipeline/"
PART_SIZE = 256 * 1024 * 1024
PUT_LIMIT = 5_000_000_000
UPSTREAM = (
    "https://huggingface.co/datasets/Oliver-Ma/IDPP-Data/resolve/"
    f"{SOURCE_REVISION}/{SOURCE_RELEASE_DIRECTORY}"
)


def download(spec: Any, destination: Path) -> None:
    if destination.exists():
        if destination.stat().st_size != spec.size or sha256_file(destination) != spec.sha256:
            raise ValueError(f"existing local archive differs: {destination}")
        return
    partial = destination.with_suffix(destination.suffix + ".part")
    offset = partial.stat().st_size if partial.exists() else 0
    if offset > spec.size:
        raise ValueError(f"partial archive is larger than expected: {partial}")
    if offset == spec.size:
        if sha256_file(partial) != spec.sha256:
            raise ValueError(f"complete partial archive SHA-256 differs: {partial}")
        os.rename(partial, destination)
        return
    url = f"{UPSTREAM}/{urllib.parse.quote(spec.filename)}?download=true"
    request = urllib.request.Request(url, headers={"User-Agent": "Task329-Raw-Intake/1.0"})
    if offset:
        request.add_header("Range", f"bytes={offset}-")
    with urllib.request.urlopen(request, timeout=120) as response:
        resumed = offset > 0 and response.status == 206
        mode = "ab" if resumed else "wb"
        with partial.open(mode) as handle:
            while True:
                block = response.read(8 * 1024 * 1024)
                if not block:
                    break
                handle.write(block)
    if partial.stat().st_size != spec.size:
        raise ValueError(f"downloaded byte count differs: {spec.filename}")
    if sha256_file(partial) != spec.sha256:
        raise ValueError(f"downloaded SHA-256 differs: {spec.filename}")
    os.rename(partial, destination)


def _tags() -> str:
    return urllib.parse.urlencode(
        {"Task": TASK_ID, "Dataset": "IDPP-Data", "SourceRevision": SOURCE_REVISION}
    )


def _head(client: Any, key: str, version_id: str | None = None) -> dict[str, Any] | None:
    arguments: dict[str, Any] = {
        "Bucket": BUCKET, "Key": key, "ChecksumMode": "ENABLED"
    }
    if version_id:
        arguments["VersionId"] = version_id
    try:
        return client.head_object(**arguments)
    except ClientError as error:
        if error.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 404:
            return None
        raise


def _record(spec: Any, key: str, head: dict[str, Any], disposition: str) -> dict[str, Any]:
    if int(head["ContentLength"]) != spec.size:
        raise ValueError(f"S3 byte count differs: {key}")
    if head.get("ServerSideEncryption") != "AES256":
        raise ValueError(f"S3 encryption differs: {key}")
    if head.get("Metadata", {}).get("source-sha256") != spec.sha256:
        raise ValueError(f"S3 source SHA metadata differs: {key}")
    if head.get("Metadata", {}).get("source-revision") != SOURCE_REVISION:
        raise ValueError(f"S3 source revision metadata differs: {key}")
    version_id = head.get("VersionId")
    if not version_id:
        raise ValueError(f"S3 VersionId missing: {key}")
    return {
        "filename": spec.filename,
        "key": key,
        "bytes": spec.size,
        "source_sha256": spec.sha256,
        "version_id": version_id,
        "etag": str(head["ETag"]).strip('"'),
        "checksum_sha256_base64": head.get("ChecksumSHA256"),
        "checksum_type": head.get("ChecksumType"),
        "server_side_encryption": head.get("ServerSideEncryption"),
        "disposition": disposition,
    }


def upload_small(client: Any, spec: Any, path: Path, key: str) -> None:
    digest = base64.b64encode(bytes.fromhex(spec.sha256)).decode("ascii")
    with path.open("rb") as body:
        client.put_object(
            Bucket=BUCKET, Key=key, Body=body, ContentLength=spec.size,
            ChecksumSHA256=digest, IfNoneMatch="*", ServerSideEncryption="AES256",
            Metadata={"source-sha256": spec.sha256, "source-revision": SOURCE_REVISION},
            Tagging=_tags(),
        )


def upload_multipart(client: Any, spec: Any, path: Path, key: str) -> None:
    created = client.create_multipart_upload(
        Bucket=BUCKET, Key=key, ChecksumAlgorithm="SHA256", ChecksumType="COMPOSITE",
        ServerSideEncryption="AES256",
        Metadata={"source-sha256": spec.sha256, "source-revision": SOURCE_REVISION},
        Tagging=_tags(),
    )
    upload_id = created["UploadId"]
    parts: list[dict[str, Any]] = []
    try:
        with path.open("rb") as handle:
            number = 1
            while True:
                payload = handle.read(PART_SIZE)
                if not payload:
                    break
                checksum = base64.b64encode(hashlib.sha256(payload).digest()).decode("ascii")
                response = client.upload_part(
                    Bucket=BUCKET, Key=key, UploadId=upload_id, PartNumber=number,
                    Body=payload, ContentLength=len(payload), ChecksumSHA256=checksum,
                )
                if response.get("ChecksumSHA256") != checksum:
                    raise ValueError(f"S3 part checksum differs: {key} part {number}")
                parts.append(
                    {"ETag": response["ETag"], "PartNumber": number,
                     "ChecksumSHA256": checksum}
                )
                number += 1
        client.complete_multipart_upload(
            Bucket=BUCKET, Key=key, UploadId=upload_id,
            MultipartUpload={"Parts": parts}, ChecksumType="COMPOSITE",
            MpuObjectSize=spec.size, IfNoneMatch="*",
        )
    except Exception:
        client.abort_multipart_upload(Bucket=BUCKET, Key=key, UploadId=upload_id)
        raise


def upload(client: Any, spec: Any, path: Path) -> dict[str, Any]:
    key = PREFIX + spec.filename
    existing = _head(client, key)
    if existing is not None:
        return _record(spec, key, existing, "existing_verified_head")
    if spec.size < PUT_LIMIT:
        upload_small(client, spec, path, key)
    else:
        upload_multipart(client, spec, path, key)
    head = _head(client, key)
    if head is None:
        raise ValueError(f"uploaded object is not readable: {key}")
    return _record(spec, key, head, "created")


def current_keys(client: Any) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    result: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=BUCKET, Prefix=PREFIX):
        result.extend(page.get("Contents", []))
    return sorted(result, key=lambda item: item["Key"].encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    args.raw_root.mkdir(parents=True, exist_ok=True)
    client = boto3.client("s3", region_name=args.region)
    before = current_keys(client)
    expected_keys = {PREFIX + spec.filename for spec in ARCHIVES}
    unexpected = [item["Key"] for item in before if item["Key"] not in expected_keys]
    if unexpected:
        raise ValueError(f"Raw prefix has unexpected existing keys: {unexpected}")
    records = []
    for spec in ARCHIVES:
        path = args.raw_root / spec.filename
        download(spec, path)
        records.append(upload(client, spec, path))
    after = current_keys(client)
    if {item["Key"] for item in after} != expected_keys:
        raise ValueError("post-upload Raw key set differs from exact five archives")
    if sum(int(item["Size"]) for item in after) != RAW_ARCHIVE_BYTES:
        raise ValueError("post-upload Raw byte total differs")
    receipt = {
        "schema_version": "task329-raw-intake/1",
        "task": TASK_ID,
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "prefix": PREFIX,
        "region": args.region,
        "object_count": len(records),
        "object_bytes": sum(item["bytes"] for item in records),
        "records": records,
        "all_version_bound": all(item["version_id"] for item in records),
        "all_aes256": all(item["server_side_encryption"] == "AES256" for item in records),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: receipt[key] for key in (
        "object_count", "object_bytes", "all_version_bound", "all_aes256"
    )}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
