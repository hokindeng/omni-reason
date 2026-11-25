"""Exact-VersionId Raw reads for frozen CoinVE publisher members."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from .config import OWNER_TAG_VALUE, REGION


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def make_s3_client(*, profile: str | None = None, region: str = REGION):
    import boto3
    from botocore.config import Config

    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client(
        "s3",
        config=Config(
            connect_timeout=30,
            read_timeout=180,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )


def download_raw(client, record: dict[str, Any], destination: Path) -> str:
    request = {
        "Bucket": record["bucket"],
        "Key": record["key"],
        "VersionId": record["version_id"],
    }
    head = client.head_object(**request)
    if (
        int(head["ContentLength"]) != int(record["size"])
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != record["sha256"]
    ):
        raise ValueError("exact Raw object metadata differs")
    tags = client.get_object_tagging(**request)
    tag_map = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    if tag_map.get("Owner") != OWNER_TAG_VALUE:
        raise ValueError("exact Raw object Owner tag differs")
    response = client.get_object(**request)
    body = response["Body"]
    digest = hashlib.sha256()
    observed = 0
    try:
        with destination.open("xb") as output:
            while chunk := body.read(8 * 1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                observed += len(chunk)
    finally:
        body.close()
    value = digest.hexdigest()
    if observed != int(record["size"]) or value != record["sha256"]:
        raise ValueError("exact Raw object body differs")
    return value
