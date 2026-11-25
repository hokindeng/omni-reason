"""Conditional create-only S3 publication with exact-version readback."""

import hashlib
from pathlib import Path
from typing import Any

from botocore.exceptions import ClientError

from .config import OWNER, TASK_ID
from .media import FOUR_FILES, sha256_file


def publish_sample_s3(
    client: Any, sample_dir: Path, *, bucket: str, prefix: str
) -> list[dict[str, Any]]:
    if not prefix.endswith("/"):
        raise ValueError("S3 prefix must end in /")
    records = []
    for name in FOUR_FILES:
        path = sample_dir / name
        key = f"{prefix}{sample_dir.name}/{name}"
        sha256 = sha256_file(path)
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=path.read_bytes(),
                ServerSideEncryption="AES256",
                IfNoneMatch="*",
                Metadata={"sha256": sha256},
                Tagging=f"Owner={OWNER}&Task={TASK_ID}",
            )
            version_id = response.get("VersionId")
            action = "created"
        except ClientError as error:
            if error.response.get("Error", {}).get("Code") not in {
                "PreconditionFailed",
                "412",
            }:
                raise
            head = client.head_object(Bucket=bucket, Key=key)
            version_id = head.get("VersionId")
            action = "verified-existing"
        if not version_id or version_id == "null":
            raise ValueError("versioned S3 destination required")
        request = {"Bucket": bucket, "Key": key}
        if version_id:
            request["VersionId"] = version_id
        remote = client.get_object(**request)
        body = remote["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        tags = {
            item["Key"]: item["Value"]
            for item in client.get_object_tagging(**request)["TagSet"]
        }
        if (
            hashlib.sha256(payload).hexdigest() != sha256
            or tags.get("Owner") != OWNER
            or tags.get("Task") != TASK_ID
        ):
            raise ValueError(
                f"S3 readback/tag verification failed: s3://{bucket}/{key}"
            )
        records.append(
            {
                "key": key,
                "version_id": version_id,
                "bytes": len(payload),
                "sha256": sha256,
                "action": action,
            }
        )
    return records
