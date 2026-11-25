from __future__ import annotations

import hashlib
from pathlib import Path

import boto3
from botocore.exceptions import ClientError


def _parse(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError("S3 prefix must start with s3://")
    bucket, _, key = uri[5:].partition("/")
    if not bucket or not key:
        raise ValueError("S3 prefix must include bucket and key")
    return bucket, key.rstrip("/")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def publish_sample(
    sample: Path, prefix: str, *, profile: str | None, region: str
) -> dict[str, int]:
    bucket, root = _parse(prefix)
    client = boto3.Session(profile_name=profile, region_name=region).client("s3")
    total = 0
    for filename in (
        "input_video.mp4",
        "target_video.mp4",
        "prompt.txt",
        "metadata.json",
    ):
        data = (sample / filename).read_bytes()
        key = f"{root}/{sample.name}/{filename}"
        try:
            existing = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        except client.exceptions.NoSuchKey:
            existing = None
        except ClientError as error:
            if error.response["Error"]["Code"] not in {"404", "NoSuchKey"}:
                raise
            existing = None
        if existing is None:
            try:
                client.put_object(
                    Bucket=bucket,
                    Key=key,
                    Body=data,
                    ServerSideEncryption="AES256",
                    IfNoneMatch="*",
                )
            except ClientError as error:
                if error.response["Error"]["Code"] not in {
                    "PreconditionFailed",
                    "412",
                }:
                    raise
                existing = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if existing is not None and _sha256(existing) != _sha256(data):
            raise FileExistsError(
                f"refusing to overwrite differing s3://{bucket}/{key}"
            )
        observed = client.get_object(Bucket=bucket, Key=key)["Body"].read()
        if _sha256(observed) != _sha256(data):
            raise OSError(f"S3 readback mismatch: s3://{bucket}/{key}")
        total += len(data)
    return {"objects": 4, "bytes": total}
