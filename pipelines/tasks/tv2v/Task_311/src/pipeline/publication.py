"""Create-only, exact-VersionId Task 311 S3 publication and reconciliation."""

from __future__ import annotations

import base64
import hashlib
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotocoreConfig
from botocore.exceptions import ClientError

from .composite_raw import parse_s3_uri
from .config import EXPECTED_SAMPLE_FILES, TASK_ID
from .source import sha256_file

EXPECTED_ACCOUNT = "__OMNI_AWS_ACCOUNT__"
OWNER_TAG = "task-owner"
CONTENT_TYPES = {
    "input_video.mp4": "video/mp4",
    "target_video.mp4": "video/mp4",
    "prompt.txt": "text/plain; charset=utf-8",
    "metadata.json": "application/json",
}


def s3_client(profile: str | None, region: str) -> Any:
    session = boto3.Session(profile_name=profile, region_name=region)
    if session.client("sts", region_name=region).get_caller_identity()["Account"] != (
        EXPECTED_ACCOUNT
    ):
        raise ValueError("AWS account differs from frozen Task 311 destination")
    return session.client(
        "s3",
        region_name=region,
        config=BotocoreConfig(
            signature_version="s3v4",
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )


def _sha256_stream(stream: Any) -> tuple[int, str]:
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
        size += len(block)
        digest.update(block)
    return size, digest.hexdigest()


def _head_or_none(client: Any, *, bucket: str, key: str) -> dict[str, Any] | None:
    try:
        return client.head_object(Bucket=bucket, Key=key, ChecksumMode="ENABLED")
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if code in {"404", "NoSuchKey", "NotFound"} or status == 404:
            return None
        raise


def _tag_map(client: Any, *, bucket: str, key: str, version_id: str) -> dict[str, str]:
    response = client.get_object_tagging(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
    )
    return {item["Key"]: item["Value"] for item in response.get("TagSet", [])}


def _expected_metadata(
    *,
    sample_id: str,
    name: str,
    pipeline_commit: str,
    execution_id: str,
    sha256: str,
) -> dict[str, str]:
    return {
        "sha256": sha256,
        "task-id": TASK_ID,
        "sample-id": sample_id,
        "file-name": name,
        "pipeline-commit": pipeline_commit,
        "execution-id": execution_id,
    }


def verify_object_version(
    client: Any,
    *,
    record: dict[str, Any],
    stage: str,
    full_readback: bool = True,
) -> dict[str, Any]:
    bucket, key = parse_s3_uri(record["s3_uri"])
    version_id = record.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Published object lacks VersionId: {record['s3_uri']}")
    head = client.head_object(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
        ChecksumMode="ENABLED",
    )
    expected_checksum = base64.b64encode(bytes.fromhex(record["sha256"])).decode(
        "ascii"
    )
    if (
        int(head["ContentLength"]) != int(record["bytes"])
        or head.get("VersionId") != version_id
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("ChecksumSHA256") != expected_checksum
        or head.get("ContentType") != record["content_type"]
        or head.get("Metadata") != record["metadata"]
    ):
        raise ValueError(f"Published object head differs: {record['s3_uri']}")
    tags = _tag_map(client, bucket=bucket, key=key, version_id=version_id)
    expected_tags = {"Owner": OWNER_TAG, "Task": TASK_ID, "Stage": stage}
    if tags != expected_tags:
        raise ValueError(f"Published object tags differ: {record['s3_uri']}")
    if full_readback:
        response = client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        try:
            observed_bytes, observed_sha256 = _sha256_stream(response["Body"])
        finally:
            response["Body"].close()
        if (
            response.get("VersionId") != version_id
            or response.get("ChecksumSHA256") != expected_checksum
            or observed_bytes != int(record["bytes"])
            or observed_sha256 != record["sha256"]
        ):
            raise ValueError(
                f"Published object full readback differs: {record['s3_uri']}"
            )
    return {
        **record,
        "server_side_encryption": "AES256",
        "checksum_sha256": expected_checksum,
        "tags": tags,
        "full_readback_status": "PASS" if full_readback else "NOT_REPEATED",
    }


def publish_file_create_only(
    client: Any,
    *,
    path: Path,
    prefix: str,
    sample_id: str,
    pipeline_commit: str,
    execution_id: str,
    stage: str,
) -> dict[str, Any]:
    if path.name not in EXPECTED_SAMPLE_FILES or path.name not in CONTENT_TYPES:
        raise ValueError(f"Non-canonical Task 311 payload file: {path}")
    if stage not in {"Validation", "Final"}:
        raise ValueError(f"Unsupported publication Stage: {stage}")
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"Payload file is absent or empty: {path}")
    normalized_prefix = prefix.rstrip("/") + "/"
    bucket, root_key = parse_s3_uri(normalized_prefix)
    key = f"{root_key.rstrip('/')}/{sample_id}/{path.name}"
    size = path.stat().st_size
    digest = sha256_file(path)
    metadata = _expected_metadata(
        sample_id=sample_id,
        name=path.name,
        pipeline_commit=pipeline_commit,
        execution_id=execution_id,
        sha256=digest,
    )
    expected: dict[str, Any] = {
        "s3_uri": f"s3://{bucket}/{key}",
        "key": key,
        "bytes": size,
        "sha256": digest,
        "content_type": CONTENT_TYPES[path.name],
        "metadata": metadata,
    }
    current = _head_or_none(client, bucket=bucket, key=key)
    if current is not None:
        version_id = current.get("VersionId")
        verified = verify_object_version(
            client,
            record={**expected, "version_id": version_id},
            stage=stage,
        )
        return {**verified, "status": "SKIPPED_EXACT"}
    checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
    with path.open("rb") as stream:
        try:
            response = client.put_object(
                Bucket=bucket,
                Key=key,
                Body=stream,
                ContentLength=size,
                ContentType=CONTENT_TYPES[path.name],
                Metadata=metadata,
                ChecksumSHA256=checksum,
                ServerSideEncryption="AES256",
                Tagging=f"Owner={OWNER_TAG}&Task={TASK_ID}&Stage={stage}",
                IfNoneMatch="*",
            )
        except ClientError as error:
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if status == 412:
                raise ValueError(
                    f"Create-only publication race detected: s3://{bucket}/{key}"
                ) from error
            raise
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"S3 upload returned no VersionId: s3://{bucket}/{key}")
    verified = verify_object_version(
        client,
        record={**expected, "version_id": version_id},
        stage=stage,
    )
    return {**verified, "status": "CREATED"}


def prefix_state(client: Any, prefix: str) -> dict[str, Any]:
    normalized_prefix = prefix.rstrip("/") + "/"
    bucket, root_key = parse_s3_uri(normalized_prefix)
    version_pages = client.get_paginator("list_object_versions").paginate(
        Bucket=bucket,
        Prefix=root_key,
    )
    versions: list[dict[str, Any]] = []
    delete_markers: list[dict[str, Any]] = []
    for page in version_pages:
        versions.extend(page.get("Versions", []))
        delete_markers.extend(page.get("DeleteMarkers", []))
    upload_pages = client.get_paginator("list_multipart_uploads").paginate(
        Bucket=bucket,
        Prefix=root_key,
    )
    uploads = [item for page in upload_pages for item in page.get("Uploads", [])]
    return {
        "prefix": normalized_prefix,
        "versions": sorted(
            (
                {
                    "key": item["Key"],
                    "version_id": item["VersionId"],
                    "is_latest": bool(item["IsLatest"]),
                    "bytes": int(item["Size"]),
                }
                for item in versions
            ),
            key=lambda item: (item["key"], item["version_id"]),
        ),
        "delete_markers": sorted(
            (
                {
                    "key": item["Key"],
                    "version_id": item["VersionId"],
                    "is_latest": bool(item["IsLatest"]),
                }
                for item in delete_markers
            ),
            key=lambda item: (item["key"], item["version_id"]),
        ),
        "multipart_uploads": sorted(
            ({"key": item["Key"], "upload_id": item["UploadId"]} for item in uploads),
            key=lambda item: (item["key"], item["upload_id"]),
        ),
    }


def assert_prefix_empty(client: Any, prefix: str) -> dict[str, Any]:
    state = prefix_state(client, prefix)
    if state["versions"] or state["delete_markers"] or state["multipart_uploads"]:
        raise ValueError(f"Destination prefix is not empty: {prefix}")
    return {**state, "status": "PASS_EMPTY"}


def reconcile_prefix(
    client: Any,
    *,
    prefix: str,
    records: list[dict[str, Any]],
    stage: str,
    full_readback: bool = True,
) -> dict[str, Any]:
    state = prefix_state(client, prefix)
    expected = {record["key"]: record for record in records}
    if len(expected) != len(records):
        raise ValueError("Publication records repeat an S3 key")
    versions_by_key: dict[str, list[dict[str, Any]]] = {}
    for version in state["versions"]:
        versions_by_key.setdefault(version["key"], []).append(version)
    if (
        set(versions_by_key) != set(expected)
        or any(len(items) != 1 for items in versions_by_key.values())
        or state["delete_markers"]
        or state["multipart_uploads"]
    ):
        raise ValueError("Published prefix version inventory differs")
    verified = []
    for key in sorted(expected):
        version = versions_by_key[key][0]
        record = expected[key]
        if (
            not version["is_latest"]
            or version["version_id"] != record["version_id"]
            or version["bytes"] != record["bytes"]
        ):
            raise ValueError(f"Published prefix current version differs: {key}")
        verified.append(
            verify_object_version(
                client,
                record=record,
                stage=stage,
                full_readback=full_readback,
            )
        )
    return {
        "status": "PASS",
        "prefix": state["prefix"],
        "object_count": len(verified),
        "bytes": sum(item["bytes"] for item in verified),
        "delete_marker_count": 0,
        "multipart_upload_count": 0,
        "full_readback_count": len(verified) if full_readback else 0,
    }
