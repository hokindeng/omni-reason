"""Create-only, version-aware S3 storage helpers."""

from __future__ import annotations

import base64
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

from botocore.exceptions import BotoCoreError
from botocore.exceptions import ClientError

DOWNLOAD_ATTEMPTS = 5


@dataclass(frozen=True)
class S3Identity:
    uri: str
    version_id: str
    bytes: int
    sha256: str
    etag: str
    checksum_sha256_base64: str

    def manifest_dict(self) -> dict[str, object]:
        return asdict(self)


def split_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"not an S3 URI: {uri}")
    bucket, separator, key = uri[5:].partition("/")
    if not bucket or not separator or not key:
        raise ValueError(f"incomplete S3 URI: {uri}")
    return bucket, key


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class S3Store:
    def __init__(self, client: object) -> None:
        self.client = client

    def _existing(self, uri: str, expected_sha256: str) -> S3Identity | None:
        bucket, key = split_s3_uri(uri)
        try:
            head = self.client.head_object(  # type: ignore[attr-defined]
                Bucket=bucket, Key=key, ChecksumMode="ENABLED"
            )
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise
        metadata = head.get("Metadata", {})
        if metadata.get("sha256") != expected_sha256:
            raise FileExistsError(
                f"refusing to overwrite colliding object with different identity: {uri}"
            )
        checksum = str(head.get("ChecksumSHA256") or "")
        expected_checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
        if checksum and checksum != expected_checksum:
            raise ValueError(f"S3 checksum disagrees with sha256 metadata: {uri}")
        version_id = str(head.get("VersionId") or "")
        if not version_id:
            raise ValueError(f"versioned Raw object lacks VersionId: {uri}")
        return S3Identity(
            uri=uri,
            version_id=version_id,
            bytes=int(head["ContentLength"]),
            sha256=expected_sha256,
            etag=str(head.get("ETag", "")).strip('"'),
            checksum_sha256_base64=checksum or expected_checksum,
        )

    def put_file_no_overwrite(
        self,
        source: str | Path,
        *,
        uri: str,
        content_type: str,
        extra_metadata: dict[str, str] | None = None,
    ) -> S3Identity:
        path = Path(source)
        digest = sha256_file(path)
        bucket, key = split_s3_uri(uri)
        checksum = base64.b64encode(bytes.fromhex(digest)).decode("ascii")
        metadata = {"sha256": digest, **(extra_metadata or {})}
        with path.open("rb") as handle:
            try:
                result = self.client.put_object(  # type: ignore[attr-defined]
                    Bucket=bucket,
                    Key=key,
                    Body=handle,
                    ContentType=content_type,
                    Metadata=metadata,
                    ChecksumSHA256=checksum,
                    IfNoneMatch="*",
                    ServerSideEncryption="AES256",
                )
            except ClientError as error:
                status = error.response.get("ResponseMetadata", {}).get("HTTPStatusCode")
                code = str(error.response.get("Error", {}).get("Code", ""))
                if status == 412 or code in {"PreconditionFailed", "ConditionalRequestConflict"}:
                    existing = self._existing(uri, digest)
                    if existing is None:
                        raise FileExistsError(f"destination collision: {uri}") from error
                    if existing.bytes != path.stat().st_size:
                        raise ValueError(f"existing object byte count disagrees: {uri}")
                    return existing
                raise
        version_id = str(result.get("VersionId") or "")
        if not version_id:
            raise ValueError(f"Raw write did not return VersionId: {uri}")
        observed = self._existing(uri, digest)
        if observed is None or observed.version_id != version_id:
            raise ValueError(f"Raw read-after-write identity mismatch: {uri}")
        return observed

    def put_bytes_no_overwrite(
        self,
        payload: bytes,
        *,
        uri: str,
        content_type: str,
        temporary_directory: str | Path,
        extra_metadata: dict[str, str] | None = None,
    ) -> S3Identity:
        digest = hashlib.sha256(payload).hexdigest()
        path = Path(temporary_directory) / f"{digest}.tmp"
        path.write_bytes(payload)
        return self.put_file_no_overwrite(
            path,
            uri=uri,
            content_type=content_type,
            extra_metadata=extra_metadata,
        )

    def download_version(
        self,
        *,
        identity: S3Identity,
        destination: str | Path,
    ) -> S3Identity:
        bucket, key = split_s3_uri(identity.uri)
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        for _attempt in range(DOWNLOAD_ATTEMPTS):
            body = None
            try:
                response = self.client.get_object(  # type: ignore[attr-defined]
                    Bucket=bucket,
                    Key=key,
                    VersionId=identity.version_id,
                    ChecksumMode="ENABLED",
                )
                body = response["Body"]
                digest = hashlib.sha256()
                count = 0
                with path.open("wb") as handle:
                    while chunk := body.read(1024 * 1024):
                        handle.write(chunk)
                        digest.update(chunk)
                        count += len(chunk)
                if count != identity.bytes or digest.hexdigest() != identity.sha256:
                    raise OSError("truncated or corrupt versioned response body")
                return identity
            except (BotoCoreError, OSError) as error:
                last_error = error
            finally:
                if body is not None:
                    body.close()
        raise ValueError(
            f"versioned S3 readback failed after {DOWNLOAD_ATTEMPTS} attempts: "
            f"{identity.uri}: {last_error}"
        )
