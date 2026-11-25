from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import boto3
from botocore.exceptions import ClientError

MULTIPART_THRESHOLD = 5 * 1024**3
MULTIPART_CHUNK_SIZE = 128 * 1024**2


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def digest(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("must be a lowercase SHA-256 digest")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Conditionally stage one verified Task 133 Raw object"
    )
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--key", required=True)
    parser.add_argument("--expected-bytes", type=positive_int, required=True)
    parser.add_argument("--expected-sha256", type=digest, required=True)
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--profile")
    parser.add_argument("--receipt", type=Path, required=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def validate_source(
    path: Path,
    *,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    if not path.is_file():
        raise ValueError(f"Raw source is not a file: {path}")
    observed_bytes = path.stat().st_size
    if observed_bytes != expected_bytes:
        raise ValueError(
            f"Raw source byte count differs: {observed_bytes} != {expected_bytes}"
        )
    observed_sha256 = file_sha256(path)
    if observed_sha256 != expected_sha256:
        raise ValueError(
            f"Raw source SHA-256 differs: {observed_sha256} != {expected_sha256}"
        )


def _head(client: Any, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def verify_remote(
    client: Any,
    *,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    response = client.get_object(Bucket=bucket, Key=key)
    checksum = hashlib.sha256()
    observed_bytes = 0
    body = response["Body"]
    try:
        for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
            observed_bytes += len(chunk)
            checksum.update(chunk)
    finally:
        body.close()
    observed_sha256 = checksum.hexdigest()
    if observed_bytes != expected_bytes or observed_sha256 != expected_sha256:
        raise ValueError(
            f"S3 Raw readback differs: s3://{bucket}/{key}: "
            f"{observed_bytes}/{observed_sha256}"
        )
    return {
        "bytes": observed_bytes,
        "sha256": observed_sha256,
        "etag": str(response.get("ETag") or "").strip('"'),
        "version_id": str(response.get("VersionId") or ""),
        "server_side_encryption": str(response.get("ServerSideEncryption") or ""),
        "metadata": dict(response.get("Metadata") or {}),
    }


def _put_small(
    client: Any,
    *,
    source: Path,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    with source.open("rb") as stream:
        client.put_object(
            Bucket=bucket,
            Key=key,
            Body=stream,
            ContentLength=expected_bytes,
            ChecksumSHA256=checksum,
            IfNoneMatch="*",
            Metadata={"sha256": expected_sha256},
            ServerSideEncryption="AES256",
        )


def _put_multipart(
    client: Any,
    *,
    source: Path,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha256: str,
) -> None:
    created = client.create_multipart_upload(
        Bucket=bucket,
        Key=key,
        ChecksumAlgorithm="SHA256",
        ChecksumType="COMPOSITE",
        Metadata={"sha256": expected_sha256},
        ServerSideEncryption="AES256",
    )
    upload_id = created["UploadId"]
    parts: list[dict[str, Any]] = []
    try:
        with source.open("rb") as stream:
            part_number = 1
            while True:
                chunk = stream.read(MULTIPART_CHUNK_SIZE)
                if not chunk:
                    break
                part_checksum = base64.b64encode(hashlib.sha256(chunk).digest()).decode(
                    "ascii"
                )
                uploaded = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=chunk,
                    ContentLength=len(chunk),
                    ChecksumSHA256=part_checksum,
                )
                parts.append(
                    {
                        "ETag": uploaded["ETag"],
                        "ChecksumSHA256": uploaded["ChecksumSHA256"],
                        "PartNumber": part_number,
                    }
                )
                part_number += 1
        client.complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            ChecksumType="COMPOSITE",
            IfNoneMatch="*",
            MpuObjectSize=expected_bytes,
        )
    except Exception:
        client.abort_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
        )
        raise


def stage(
    client: Any,
    *,
    source: Path,
    bucket: str,
    key: str,
    expected_bytes: int,
    expected_sha256: str,
) -> dict[str, Any]:
    validate_source(
        source,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
    )
    head = _head(client, bucket, key)
    action = "skipped-valid-existing"
    if head is None:
        try:
            if expected_bytes < MULTIPART_THRESHOLD:
                _put_small(
                    client,
                    source=source,
                    bucket=bucket,
                    key=key,
                    expected_bytes=expected_bytes,
                    expected_sha256=expected_sha256,
                )
            else:
                _put_multipart(
                    client,
                    source=source,
                    bucket=bucket,
                    key=key,
                    expected_bytes=expected_bytes,
                    expected_sha256=expected_sha256,
                )
            action = "uploaded"
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code not in {"PreconditionFailed", "412", "ConditionalRequestConflict"}:
                raise
    else:
        remote_bytes = int(head["ContentLength"])
        remote_sha256 = (head.get("Metadata") or {}).get("sha256")
        if remote_bytes != expected_bytes or remote_sha256 != expected_sha256:
            raise FileExistsError(f"refusing Raw collision: s3://{bucket}/{key}")
    remote = verify_remote(
        client,
        bucket=bucket,
        key=key,
        expected_bytes=expected_bytes,
        expected_sha256=expected_sha256,
    )
    if (
        remote["metadata"].get("sha256") != expected_sha256
        or remote["server_side_encryption"] != "AES256"
        or not remote["version_id"]
    ):
        raise ValueError(f"S3 Raw object controls differ: s3://{bucket}/{key}")
    return {
        "action": action,
        "uri": f"s3://{bucket}/{key}",
        **remote,
    }


def main() -> None:
    args = parse_args()
    session = boto3.Session(
        profile_name=args.profile,
        region_name=args.region,
    )
    client = session.client("s3")
    result = stage(
        client,
        source=args.source.resolve(),
        bucket=args.bucket,
        key=args.key,
        expected_bytes=args.expected_bytes,
        expected_sha256=args.expected_sha256,
    )
    receipt = {
        "schema_version": "task133-raw-ingest-receipt/1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "region": args.region,
        "result": result,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
