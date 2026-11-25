"""Version-aware, resumable Raw ingestion helpers for TartanAir lcam_front."""

from __future__ import annotations

import hashlib
import os
import re
import zipfile
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import boto3
import requests
from boto3.s3.transfer import TransferConfig
from botocore.exceptions import ClientError

from .config import DEFAULT_CONFIG
from .http_range import HTTPObjectIdentity
from .source import (
    SOURCE_TARTANAIR,
    TARTANAIR_DATA_REVISION,
    TARTANAIR_MANIFEST_BYTES,
    TARTANAIR_MANIFEST_LINE_COUNT,
    TARTANAIR_MANIFEST_RAW_RELATIVE_PATH,
    TARTANAIR_MANIFEST_SHA256,
    TARTANAIR_MANIFEST_URI,
    parse_tartanair_raw_receipt,
)
from .tartanair_remote import ManifestArchive, inspect_zip_contents

RAW_BUCKET = "__OMNI_TV2V_BUCKET__"
RAW_PREFIX = (
    "raw/taxonomy/"
    "Task_305_camera_egomotion_trajectory_visualization_data-pipeline/"
)
RAW_MANIFEST_VERSION_ID = "QRRn3IjReNer6DCqI22AYNmgpzvUU_XQ"
REQUIRED_TAGS = {
    "Owner": "task-owner",
    "Task": "Task_305",
    "Stage": "Raw",
    "Source": SOURCE_TARTANAIR,
}
TRANSFER_CONFIG = TransferConfig(
    multipart_threshold=64 * 1024 * 1024,
    multipart_chunksize=64 * 1024 * 1024,
    max_concurrency=4,
    use_threads=True,
)
MD5_ETAG = re.compile(r"^[0-9a-f]{32}$")


def raw_relative_path(archive: ManifestArchive) -> str:
    return f"archives/{SOURCE_TARTANAIR}/{archive.official_path}"


def raw_key(archive: ManifestArchive) -> str:
    return RAW_PREFIX + raw_relative_path(archive)


def hash_file(path: Path) -> tuple[int, str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    total = 0
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            total += len(chunk)
            sha256.update(chunk)
            md5.update(chunk)
    return total, sha256.hexdigest(), md5.hexdigest()


def download_verified_source(
    archive: ManifestArchive,
    identity: HTTPObjectIdentity,
    destination: Path,
    *,
    session: requests.Session | None = None,
) -> tuple[str, str]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_symlink() or (destination.exists() and not destination.is_file()):
        raise ValueError("source download destination must be a regular file")
    observed = destination.stat().st_size if destination.exists() else 0
    if observed > identity.size:
        raise ValueError("partial source download is larger than the bound HTTP object")
    disposition = "verified-existing"
    if observed < identity.size:
        client = session or requests.Session()
        response = None
        try:
            response = client.get(
                identity.url,
                headers={
                    "Range": f"bytes={observed}-{identity.size - 1}",
                    "If-Range": f'"{identity.etag}"',
                },
                stream=True,
                allow_redirects=True,
                timeout=120,
            )
            response.raise_for_status()
            expected_range = f"bytes {observed}-{identity.size - 1}/{identity.size}"
            response_etag = (response.headers.get("ETag") or "").strip().strip('"')
            if response.status_code != 206:
                raise OSError("official source ignored the resumable byte range")
            if response.headers.get("Content-Range") != expected_range:
                raise OSError("official source returned a mismatched Content-Range")
            if response_etag and response_etag != identity.etag:
                raise OSError("official source ETag changed during download")
            mode = "ab" if observed else "xb"
            with destination.open(mode) as handle:
                for chunk in response.iter_content(chunk_size=8 * 1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            disposition = "resumed" if observed else "created"
        finally:
            if response is not None:
                response.close()
            if session is None:
                client.close()
    total, sha256, md5 = hash_file(destination)
    if total != archive.declared_bytes or total != identity.size:
        raise ValueError("downloaded official source has the wrong byte count")
    if (
        not identity.static_large_object
        and MD5_ETAG.fullmatch(identity.etag)
        and md5 != identity.etag
    ):
        raise ValueError("downloaded official source MD5 disagrees with its HTTP ETag")
    return sha256, disposition


def local_census(path: Path, archive: ManifestArchive) -> dict[str, Any]:
    with zipfile.ZipFile(path, "r") as bundle:
        return inspect_zip_contents(bundle, archive)


def _head_or_none(s3: Any, key: str) -> dict[str, Any] | None:
    try:
        return s3.head_object(Bucket=RAW_BUCKET, Key=key)
    except ClientError as error:
        code = str(error.response.get("Error", {}).get("Code", ""))
        if code in {"404", "NoSuchKey", "NotFound"}:
            return None
        raise


def _tags(s3: Any, key: str, version_id: str) -> dict[str, str]:
    value = s3.get_object_tagging(
        Bucket=RAW_BUCKET, Key=key, VersionId=version_id
    )
    return {row["Key"]: row["Value"] for row in value.get("TagSet", [])}


def _validate_head(
    head: dict[str, Any],
    *,
    archive: ManifestArchive,
    version_id: str,
    sha256: str,
    require_metadata: bool,
) -> None:
    metadata = head.get("Metadata", {})
    if (
        head.get("VersionId") != version_id
        or head.get("ContentLength") != archive.declared_bytes
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("ContentType") != "application/zip"
    ):
        raise ValueError("Raw object head does not match the exact archive receipt")
    if require_metadata and (
        metadata.get("sha256") != sha256
        or metadata.get("official-etag") is None
        or metadata.get("official-manifest-sha256") != TARTANAIR_MANIFEST_SHA256
    ):
        raise ValueError("Raw object ingestion metadata is absent or mismatched")


def stream_s3_sha256(s3: Any, key: str, version_id: str) -> tuple[int, str]:
    response = s3.get_object(Bucket=RAW_BUCKET, Key=key, VersionId=version_id)
    body = response["Body"]
    digest = hashlib.sha256()
    total = 0
    try:
        for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
            total += len(chunk)
            digest.update(chunk)
    finally:
        body.close()
    return total, digest.hexdigest()


def upload_and_verify_raw(
    path: Path,
    archive: ManifestArchive,
    identity: HTTPObjectIdentity,
    sha256: str,
    *,
    s3: Any | None = None,
) -> tuple[str, str, dict[str, Any], str]:
    client = s3 or boto3.client("s3", region_name="us-east-1")
    key = raw_key(archive)
    current = _head_or_none(client, key)
    disposition = "verified-existing"
    if current is None:
        client.upload_file(
            str(path),
            RAW_BUCKET,
            key,
            ExtraArgs={
                "ServerSideEncryption": "AES256",
                "ContentType": "application/zip",
                "Tagging": urlencode(REQUIRED_TAGS),
                "Metadata": {
                    "sha256": sha256,
                    "official-etag": identity.etag,
                    "official-manifest-sha256": TARTANAIR_MANIFEST_SHA256,
                },
            },
            Config=TRANSFER_CONFIG,
        )
        current = _head_or_none(client, key)
        if current is None:
            raise RuntimeError("uploaded Raw object is not visible")
        disposition = "created"
    version_id = current.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError("Raw bucket did not return a version ID")
    _validate_head(
        current,
        archive=archive,
        version_id=version_id,
        sha256=sha256,
        require_metadata=True,
    )
    if _tags(client, key, version_id) != REQUIRED_TAGS:
        raise ValueError("Raw object tags are absent or mismatched")
    readback_bytes, readback_sha256 = stream_s3_sha256(client, key, version_id)
    if readback_bytes != archive.declared_bytes or readback_sha256 != sha256:
        raise ValueError("exact-version Raw readback failed SHA-256 verification")
    return version_id, disposition, current, readback_sha256


def build_raw_receipt(
    archive: ManifestArchive, *, version_id: str, sha256: str
) -> dict[str, Any]:
    relative = raw_relative_path(archive)
    value = {
        "schema_version": "task305-tartanair-raw-receipt/1",
        "task_id": "Task_305",
        "source_family": SOURCE_TARTANAIR,
        "dataset_revision": TARTANAIR_DATA_REVISION,
        "official_manifest": {
            "uri": TARTANAIR_MANIFEST_URI,
            "bytes": TARTANAIR_MANIFEST_BYTES,
            "line_count": TARTANAIR_MANIFEST_LINE_COUNT,
            "sha256": TARTANAIR_MANIFEST_SHA256,
            "raw_uri": (
                f"s3://{RAW_BUCKET}/{RAW_PREFIX}"
                f"{TARTANAIR_MANIFEST_RAW_RELATIVE_PATH.as_posix()}"
            ),
            "raw_version_id": RAW_MANIFEST_VERSION_ID,
            "raw_relative_path": TARTANAIR_MANIFEST_RAW_RELATIVE_PATH.as_posix(),
            "line_number": archive.line_number,
            "row": archive.row,
            "row_sha256": hashlib.sha256(
                (archive.row + "\n").encode("utf-8")
            ).hexdigest(),
        },
        "archive": {
            "official_path": archive.official_path,
            "uri": f"s3://{RAW_BUCKET}/{RAW_PREFIX}{relative}",
            "version_id": version_id,
            "bytes": archive.declared_bytes,
            "sha256": sha256,
            "relative_path": relative,
        },
        "status": "PASS",
    }
    parse_tartanair_raw_receipt(value)
    return value


def verify_receipt_object(
    receipt: dict[str, Any],
    *,
    s3: Any | None = None,
    readback: bool = False,
) -> dict[str, Any]:
    parsed = parse_tartanair_raw_receipt(receipt)
    archive_value = parsed["archive"]
    key = archive_value["uri"].split(f"s3://{RAW_BUCKET}/", 1)[1]
    client = s3 or boto3.client("s3", region_name="us-east-1")
    head = client.head_object(
        Bucket=RAW_BUCKET,
        Key=key,
        VersionId=archive_value["version_id"],
    )
    archive = ManifestArchive(
        line_number=parsed["official_manifest"]["line_number"],
        row=parsed["official_manifest"]["row"],
        official_path=archive_value["official_path"],
        declared_bytes=archive_value["bytes"],
        environment=archive_value["official_path"].split("/")[0],
        difficulty=archive_value["official_path"].split("/")[1],
    )
    if key != raw_key(archive):
        raise ValueError("Raw receipt URI is outside the canonical archive key")
    _validate_head(
        head,
        archive=archive,
        version_id=archive_value["version_id"],
        sha256=archive_value["sha256"],
        require_metadata=False,
    )
    if _tags(client, key, archive_value["version_id"]) != REQUIRED_TAGS:
        raise ValueError("Raw receipt object tags are absent or mismatched")
    if readback:
        total, digest = stream_s3_sha256(
            client, key, archive_value["version_id"]
        )
        if total != archive_value["bytes"] or digest != archive_value["sha256"]:
            raise ValueError("Raw receipt exact-version readback failed")
    return head
