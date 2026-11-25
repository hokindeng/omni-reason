"""Create-only, versioned Validation transport."""

from __future__ import annotations

import base64
import hashlib
import time
from pathlib import Path

from botocore.exceptions import ClientError

from .pipeline import sha


def readback(client, bucket: str, key: str, version_id: str, expected_size: int, expected_sha: str) -> dict:
    if not version_id or version_id == "null":
        raise ValueError("versioned Validation object required")
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED")
    digest = hashlib.sha256(); size = 0
    try:
        for block in response["Body"].iter_chunks(chunk_size=8 * 1024 * 1024):
            digest.update(block); size += len(block)
    finally:
        response["Body"].close()
    if size != expected_size or digest.hexdigest() != expected_sha:
        raise ValueError("S3 VersionId readback differs from local payload")
    if response.get("ServerSideEncryption") != "AES256":
        raise ValueError("Validation object is not AES256 encrypted")
    return {"key": key, "version_id": version_id, "size": size, "sha256": digest.hexdigest()}


def put_new(client, bucket: str, key: str, path: str | Path, deadline: int | None = None) -> dict:
    path = Path(path); size = path.stat().st_size; expected = sha(path)
    if deadline and time.time() > deadline - 60:
        raise RuntimeError("hard deadline approaching")
    try:
        old = client.head_object(Bucket=bucket, Key=key)
    except ClientError as exc:
        if exc.response["Error"]["Code"] not in {"404", "NoSuchKey", "NotFound"}:
            raise
    else:
        if old["ContentLength"] != size or old.get("Metadata", {}).get("sha256") != expected:
            raise ValueError("existing Validation key collision")
        return readback(client, bucket, key, old.get("VersionId"), size, expected)
    checksum = base64.b64encode(bytes.fromhex(expected)).decode("ascii")
    if size <= 64 * 1024 * 1024:
        with path.open("rb") as handle:
            response = client.put_object(
                Bucket=bucket, Key=key, Body=handle, IfNoneMatch="*",
                Metadata={"sha256": expected}, ServerSideEncryption="AES256",
                ChecksumSHA256=checksum,
            )
    else:
        upload = client.create_multipart_upload(
            Bucket=bucket, Key=key, Metadata={"sha256": expected}, ServerSideEncryption="AES256",
            ChecksumAlgorithm="SHA256",
        )["UploadId"]
        parts = []
        try:
            with path.open("rb") as handle:
                for number, block in enumerate(iter(lambda: handle.read(64 * 1024 * 1024), b""), 1):
                    if deadline and time.time() > deadline - 60:
                        raise RuntimeError("hard deadline approaching")
                    result = client.upload_part(
                        Bucket=bucket, Key=key, UploadId=upload, PartNumber=number, Body=block,
                    )
                    parts.append({"PartNumber": number, "ETag": result["ETag"]})
            response = client.complete_multipart_upload(
                Bucket=bucket, Key=key, UploadId=upload,
                MultipartUpload={"Parts": parts}, IfNoneMatch="*",
            )
        except BaseException:
            client.abort_multipart_upload(Bucket=bucket, Key=key, UploadId=upload)
            raise
    return readback(client, bucket, key, response.get("VersionId"), size, expected)
