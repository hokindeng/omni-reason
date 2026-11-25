"""Version-bound Raw reads and create-once Final publication for Task 309."""

from __future__ import annotations

import base64
import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlparse

import boto3
from botocore.config import Config
from botocore.exceptions import ClientError

from .config import EXPECTED_SAMPLE_FILES, FINAL_S3_PREFIX, TASK_ID


REGION = "us-east-2"
OWNER_TAGS = {"Owner": "task-owner", "Stage": "Final", "Task": TASK_ID}
OWNER_TAGGING = "Owner=task-owner&Stage=Final&Task=Task_309"
SINGLE_PUT_LIMIT = 4 * 1024 * 1024 * 1024
MULTIPART_PART_BYTES = 64 * 1024 * 1024


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_file(path: Path) -> dict[str, Any]:
    digest = hashlib.sha256()
    size = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
            size += len(block)
    return {
        "bytes": size,
        "sha256": digest.hexdigest(),
        "sha256_base64": base64.b64encode(digest.digest()).decode("ascii"),
    }


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/").rstrip("/")


def s3_client(profile: str | None = None) -> Any:
    session = (
        boto3.Session(profile_name=profile, region_name=REGION)
        if profile
        else boto3.Session(region_name=REGION)
    )
    return session.client(
        "s3",
        config=Config(
            connect_timeout=30,
            read_timeout=900,
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )


def exact_current_version(client: Any, *, bucket: str, key: str) -> dict[str, Any] | None:
    versions: list[dict[str, Any]] = []
    markers: list[dict[str, Any]] = []
    key_marker = version_marker = None
    while True:
        arguments: dict[str, Any] = {"Bucket": bucket, "Prefix": key}
        if key_marker is not None:
            arguments["KeyMarker"] = key_marker
        if version_marker is not None:
            arguments["VersionIdMarker"] = version_marker
        page = client.list_object_versions(**arguments)
        versions.extend(item for item in page.get("Versions", []) if item["Key"] == key)
        markers.extend(item for item in page.get("DeleteMarkers", []) if item["Key"] == key)
        if not page.get("IsTruncated"):
            break
        key_marker = page.get("NextKeyMarker")
        version_marker = page.get("NextVersionIdMarker")
    if markers or len(versions) > 1:
        raise ValueError(f"Create-once S3 key has overwrite/delete history: s3://{bucket}/{key}")
    if not versions:
        return None
    if not versions[0].get("IsLatest"):
        raise ValueError(f"S3 key's only version is not current: s3://{bucket}/{key}")
    return versions[0]


def _stream_remote(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    destination: Path | None = None,
) -> dict[str, Any]:
    response = client.get_object(Bucket=bucket, Key=key, VersionId=version_id)
    digest = hashlib.sha256()
    size = 0
    stream = None
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
        stream = destination.open("xb")
    try:
        body = response["Body"]
        try:
            for block in iter(lambda: body.read(8 * 1024 * 1024), b""):
                digest.update(block)
                size += len(block)
                if stream is not None:
                    stream.write(block)
        finally:
            body.close()
        if stream is not None:
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if stream is not None:
            stream.close()
        if destination is not None:
            destination.unlink(missing_ok=True)
        raise
    finally:
        if stream is not None and not stream.closed:
            stream.close()
    return {"bytes": size, "sha256": digest.hexdigest()}


def _verify_tags(client: Any, *, bucket: str, key: str, version_id: str) -> None:
    response = client.get_object_tagging(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
    )
    tags = {item["Key"]: item["Value"] for item in response.get("TagSet", [])}
    if tags != OWNER_TAGS:
        raise ValueError(f"Final S3 tags differ: s3://{bucket}/{key}")


def _verify_published(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    facts: dict[str, Any],
    metadata: dict[str, str],
) -> dict[str, Any]:
    head = client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    expected_metadata = {**metadata, "sha256": facts["sha256"]}
    if (
        head["ContentLength"] != facts["bytes"]
        or head.get("Metadata") != expected_metadata
        or head.get("ServerSideEncryption") != "AES256"
    ):
        raise ValueError(f"Final S3 head differs: s3://{bucket}/{key}")
    _verify_tags(client, bucket=bucket, key=key, version_id=version_id)
    readback = _stream_remote(
        client,
        bucket=bucket,
        key=key,
        version_id=version_id,
    )
    if readback != {"bytes": facts["bytes"], "sha256": facts["sha256"]}:
        raise ValueError(f"Final S3 full readback differs: s3://{bucket}/{key}")
    return {
        "key": key,
        "version_id": version_id,
        "bytes": facts["bytes"],
        "sha256": facts["sha256"],
        "etag": head["ETag"].strip('"'),
        "server_side_encryption": "AES256",
        "tags": OWNER_TAGS,
        "full_stream_readback_status": "PASS",
    }


def _single_put(
    client: Any,
    *,
    path: Path,
    bucket: str,
    key: str,
    facts: dict[str, Any],
    metadata: dict[str, str],
) -> str:
    with path.open("rb") as source:
        response = client.put_object(
            Bucket=bucket,
            Key=key,
            Body=source,
            ContentLength=facts["bytes"],
            ChecksumSHA256=facts["sha256_base64"],
            Metadata={**metadata, "sha256": facts["sha256"]},
            ServerSideEncryption="AES256",
            Tagging=OWNER_TAGGING,
            IfNoneMatch="*",
        )
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Final single PUT returned no VersionId: s3://{bucket}/{key}")
    return version_id


def _multipart_put(
    client: Any,
    *,
    path: Path,
    bucket: str,
    key: str,
    facts: dict[str, Any],
    metadata: dict[str, str],
) -> str:
    created = client.create_multipart_upload(
        Bucket=bucket,
        Key=key,
        Metadata={**metadata, "sha256": facts["sha256"]},
        ServerSideEncryption="AES256",
        Tagging=OWNER_TAGGING,
    )
    upload_id = created["UploadId"]
    completed = False
    try:
        parts = []
        with path.open("rb") as source:
            part_number = 1
            for block in iter(lambda: source.read(MULTIPART_PART_BYTES), b""):
                response = client.upload_part(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                    PartNumber=part_number,
                    Body=block,
                    ContentLength=len(block),
                )
                parts.append({"ETag": response["ETag"], "PartNumber": part_number})
                part_number += 1
        response = client.complete_multipart_upload(
            Bucket=bucket,
            Key=key,
            UploadId=upload_id,
            MultipartUpload={"Parts": parts},
            IfNoneMatch="*",
        )
        completed = True
    finally:
        if not completed:
            try:
                client.abort_multipart_upload(
                    Bucket=bucket,
                    Key=key,
                    UploadId=upload_id,
                )
            except ClientError:
                # Preserve the original completion/upload failure. A later
                # live multipart inventory remains a hard blocker.
                pass
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Final multipart upload returned no VersionId: s3://{bucket}/{key}")
    return version_id


def publish_file_create_once(
    client: Any,
    *,
    path: Path,
    key: str,
    metadata: dict[str, str],
) -> tuple[dict[str, Any], str]:
    bucket, root = parse_s3_uri(FINAL_S3_PREFIX)
    if not key.startswith(root + "/"):
        raise ValueError("Final object key is outside the canonical Task 309 prefix")
    facts = sha256_file(path)
    existing = exact_current_version(client, bucket=bucket, key=key)
    disposition = "SKIPPED_EXACT"
    if existing is None:
        try:
            if facts["bytes"] <= SINGLE_PUT_LIMIT:
                version_id = _single_put(
                    client,
                    path=path,
                    bucket=bucket,
                    key=key,
                    facts=facts,
                    metadata=metadata,
                )
            else:
                version_id = _multipart_put(
                    client,
                    path=path,
                    bucket=bucket,
                    key=key,
                    facts=facts,
                    metadata=metadata,
                )
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
            if code in {"PreconditionFailed", "ConditionalRequestConflict"} or status in {409, 412}:
                raise FileExistsError(
                    f"Final create-once race: s3://{bucket}/{key}"
                ) from error
            raise
        observed = exact_current_version(client, bucket=bucket, key=key)
        if observed is None or observed["VersionId"] != version_id:
            raise ValueError(f"Final current VersionId drifted: s3://{bucket}/{key}")
        disposition = "CREATED"
    else:
        version_id = existing["VersionId"]
    return (
        _verify_published(
            client,
            bucket=bucket,
            key=key,
            version_id=version_id,
            facts=facts,
            metadata=metadata,
        ),
        disposition,
    )


def restore_complete_sample(
    client: Any,
    *,
    output_root: Path,
    sample_id: str,
    expected_commit: str,
) -> bool:
    destination = output_root / sample_id
    if destination.exists():
        return False
    bucket, root = parse_s3_uri(FINAL_S3_PREFIX)
    versions = {
        name: exact_current_version(
            client,
            bucket=bucket,
            key=f"{root}/{sample_id}/{name}",
        )
        for name in EXPECTED_SAMPLE_FILES
    }
    if any(item is None for item in versions.values()):
        return False
    output_root.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{sample_id}.restore.", dir=output_root))
    try:
        for name in sorted(EXPECTED_SAMPLE_FILES):
            key = f"{root}/{sample_id}/{name}"
            version = versions[name]
            assert version is not None
            version_id = version["VersionId"]
            head = client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
            expected_metadata = {
                "task-id": TASK_ID,
                "sample-id": sample_id,
                "pipeline-commit": expected_commit,
            }
            metadata = head.get("Metadata", {})
            digest = metadata.get("sha256")
            if any(metadata.get(key) != value for key, value in expected_metadata.items()):
                raise ValueError(f"Final sample metadata identity differs: {sample_id}/{name}")
            if not isinstance(digest, str):
                raise ValueError(f"Final sample SHA metadata is missing: {sample_id}/{name}")
            _verify_tags(client, bucket=bucket, key=key, version_id=version_id)
            observed = _stream_remote(
                client,
                bucket=bucket,
                key=key,
                version_id=version_id,
                destination=temporary / name,
            )
            if observed != {"bytes": head["ContentLength"], "sha256": digest}:
                raise ValueError(f"Restored Final object differs: {sample_id}/{name}")
        if destination.exists():
            raise FileExistsError(f"Sample appeared during restore: {destination}")
        os.rename(temporary, destination)
        return True
    finally:
        if temporary.exists():
            for child in temporary.iterdir():
                child.unlink()
            temporary.rmdir()


def download_versioned_raw(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_bytes: int,
    expected_sha256: str,
    destination: Path,
) -> str:
    if destination.exists():
        observed = sha256_file(destination)
        if observed["bytes"] != expected_bytes or observed["sha256"] != expected_sha256:
            raise FileExistsError(f"Existing Raw cache differs: {destination}")
        return "SKIPPED_EXACT"
    destination.parent.mkdir(parents=True, exist_ok=True)
    version_token = hashlib.sha256(version_id.encode("utf-8")).hexdigest()[:16]
    temporary = destination.parent / f".{destination.name}.{version_token}.partial"
    if temporary.exists():
        raise FileExistsError(f"Incomplete Raw cache requires explicit inspection: {temporary}")
    observed = _stream_remote(
        client,
        bucket=bucket,
        key=key,
        version_id=version_id,
        destination=temporary,
    )
    if observed != {"bytes": expected_bytes, "sha256": expected_sha256}:
        raise ValueError(f"Downloaded Raw object differs: s3://{bucket}/{key}")
    try:
        os.link(temporary, destination)
    except FileExistsError as error:
        raise FileExistsError(f"Raw cache create-once race: {destination}") from error
    finally:
        temporary.unlink(missing_ok=True)
    return "CREATED"


def expected_final_keys(sample_ids: Iterable[str]) -> set[str]:
    _, root = parse_s3_uri(FINAL_S3_PREFIX)
    return {
        f"{root}/{sample_id}/{name}"
        for sample_id in sample_ids
        for name in EXPECTED_SAMPLE_FILES
    }
