"""Versioned S3 primitives with no-overwrite and complete readback checks."""

from __future__ import annotations

import base64
import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from urllib.parse import urlparse

import boto3
from botocore.client import BaseClient
from botocore.exceptions import ClientError


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"not an S3 URI: {uri}")
    key = parsed.path.lstrip("/")
    if not key:
        raise ValueError(f"S3 URI has no key: {uri}")
    return parsed.netloc, key


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _etag(value: str) -> str:
    return value.strip('"')


@dataclass(frozen=True)
class ObjectIdentity:
    uri: str
    bytes: int
    sha256: str
    etag: str
    version_id: str
    checksum_sha256: str | None

    def metadata_dict(self) -> dict[str, object]:
        return {
            "s3_uri": self.uri,
            "bytes": self.bytes,
            "sha256": self.sha256,
            "etag": self.etag,
            "version_id": self.version_id,
            "checksum_sha256": self.checksum_sha256,
        }


class S3Store:
    def __init__(self, *, client: BaseClient | None = None) -> None:
        self.client = client or boto3.client("s3")

    def require_versioning(self, bucket: str) -> None:
        status = self.client.get_bucket_versioning(Bucket=bucket).get("Status")
        if status != "Enabled":
            raise ValueError(f"S3 bucket versioning is not Enabled: {bucket}")

    def head_current(self, uri: str) -> dict[str, Any] | None:
        bucket, key = parse_s3_uri(uri)
        try:
            return self.client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

    def head_version(self, uri: str, *, version_id: str) -> dict[str, Any]:
        bucket, key = parse_s3_uri(uri)
        response = self.client.head_object(
            Bucket=bucket, Key=key, VersionId=version_id, ChecksumMode="ENABLED"
        )
        if response.get("VersionId") != version_id:
            raise ValueError(f"S3 VersionId drift for {uri}")
        return response

    def current_identity(self, uri: str) -> ObjectIdentity | None:
        head = self.head_current(uri)
        if head is None:
            return None
        sha256 = str(head.get("Metadata", {}).get("sha256") or "")
        version_id = str(head.get("VersionId") or "")
        if len(sha256) != 64 or not version_id:
            raise ValueError(f"current S3 object lacks bound SHA-256/VersionId: {uri}")
        checksum = head.get("ChecksumSHA256")
        return ObjectIdentity(
            uri=uri,
            bytes=int(head["ContentLength"]),
            sha256=sha256,
            etag=_etag(str(head["ETag"])),
            version_id=version_id,
            checksum_sha256=str(checksum) if checksum is not None else None,
        )

    def put_file_no_overwrite(
        self,
        path: str | Path,
        *,
        uri: str,
        content_type: str,
        metadata: dict[str, str] | None = None,
    ) -> ObjectIdentity:
        source = Path(path)
        digest_hex = sha256_file(source)
        digest_b64 = base64.b64encode(bytes.fromhex(digest_hex)).decode("ascii")
        bucket, key = parse_s3_uri(uri)
        object_metadata = {"sha256": digest_hex, **(metadata or {})}
        with source.open("rb") as body:
            response = self.client.put_object(
                Bucket=bucket,
                Key=key,
                Body=body,
                ContentLength=source.stat().st_size,
                ContentType=content_type,
                Metadata=object_metadata,
                ChecksumAlgorithm="SHA256",
                ChecksumSHA256=digest_b64,
                IfNoneMatch="*",
            )
        version_id = str(response.get("VersionId") or "")
        if not version_id:
            raise ValueError(f"versioned S3 PUT returned no VersionId for {uri}")
        head = self.head_version(uri, version_id=version_id)
        if (
            int(head["ContentLength"]) != source.stat().st_size
            or head.get("Metadata", {}).get("sha256") != digest_hex
        ):
            raise ValueError(f"S3 PUT identity mismatch for {uri}")
        checksum = head.get("ChecksumSHA256") or response.get("ChecksumSHA256")
        if checksum is not None and str(checksum) != digest_b64:
            raise ValueError(f"S3 SHA-256 checksum header mismatch for {uri}")
        return ObjectIdentity(
            uri=uri,
            bytes=source.stat().st_size,
            sha256=digest_hex,
            etag=_etag(str(head["ETag"])),
            version_id=version_id,
            checksum_sha256=str(checksum) if checksum is not None else None,
        )

    def download_version(
        self,
        *,
        uri: str,
        version_id: str,
        destination: str | Path,
        expected_bytes: int,
        expected_sha256: str,
    ) -> ObjectIdentity:
        bucket, key = parse_s3_uri(uri)
        response = self.client.get_object(
            Bucket=bucket,
            Key=key,
            VersionId=version_id,
            ChecksumMode="ENABLED",
        )
        if response.get("VersionId") != version_id:
            raise ValueError(f"S3 GET VersionId drift for {uri}")
        target = Path(destination)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_name(f".{target.name}.partial")
        digest = hashlib.sha256()
        written = 0
        try:
            with temporary.open("wb") as handle:
                body: BinaryIO = response["Body"]
                while chunk := body.read(1024 * 1024):
                    handle.write(chunk)
                    digest.update(chunk)
                    written += len(chunk)
                handle.flush()
                os.fsync(handle.fileno())
            observed_sha256 = digest.hexdigest()
            if written != expected_bytes or observed_sha256 != expected_sha256:
                raise ValueError(f"S3 GET readback mismatch for {uri}")
            temporary.replace(target)
        finally:
            if temporary.exists():
                temporary.unlink()
        checksum = response.get("ChecksumSHA256")
        return ObjectIdentity(
            uri=uri,
            bytes=written,
            sha256=expected_sha256,
            etag=_etag(str(response["ETag"])),
            version_id=version_id,
            checksum_sha256=str(checksum) if checksum is not None else None,
        )

    def list_current(self, prefix_uri: str) -> list[dict[str, Any]]:
        bucket, prefix = parse_s3_uri(prefix_uri)
        paginator = self.client.get_paginator("list_objects_v2")
        result: list[dict[str, Any]] = []
        for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
            result.extend(page.get("Contents", []))
        return result
