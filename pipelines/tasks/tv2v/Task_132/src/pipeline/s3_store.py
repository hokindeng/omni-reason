from __future__ import annotations

import hashlib
import mimetypes
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class ObjectRecord:
    uri: str
    bytes: int
    sha256: str
    version_id: str
    etag: str
    action: str


def split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.lstrip("/"):
        raise ValueError(f"invalid S3 object URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class S3Store:
    def __init__(self, *, profile: str | None, region: str) -> None:
        import boto3

        session = boto3.Session(profile_name=profile, region_name=region)
        self.client = session.client("s3")

    def _head(self, bucket: str, key: str) -> dict | None:
        from botocore.exceptions import ClientError

        try:
            return self.client.head_object(Bucket=bucket, Key=key)
        except ClientError as error:
            code = str(error.response.get("Error", {}).get("Code", ""))
            if code in {"404", "NoSuchKey", "NotFound"}:
                return None
            raise

    def verify(self, uri: str, *, expected_bytes: int, expected_sha256: str) -> ObjectRecord:
        bucket, key = split_s3_uri(uri)
        response = self.client.get_object(Bucket=bucket, Key=key)
        digest = hashlib.sha256()
        observed_bytes = 0
        body = response["Body"]
        try:
            for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                observed_bytes += len(chunk)
                digest.update(chunk)
        finally:
            body.close()
        observed_sha256 = digest.hexdigest()
        if observed_bytes != expected_bytes or observed_sha256 != expected_sha256:
            raise ValueError(f"S3 readback identity mismatch: {uri}")
        return ObjectRecord(
            uri=uri,
            bytes=observed_bytes,
            sha256=observed_sha256,
            version_id=str(response.get("VersionId") or ""),
            etag=str(response.get("ETag") or "").strip('"'),
            action="verified",
        )

    def download_verified(
        self,
        uri: str,
        destination: Path,
        *,
        expected_bytes: int,
        expected_sha256: str,
    ) -> str:
        destination = Path(destination)
        if destination.exists():
            if (
                destination.stat().st_size != expected_bytes
                or file_sha256(destination) != expected_sha256
            ):
                raise FileExistsError(
                    f"invalid local cache entry will not be overwritten: {destination}"
                )
            return "skipped-valid-existing"
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.partial")
        if temporary.exists():
            temporary.unlink()
        bucket, key = split_s3_uri(uri)
        response = self.client.get_object(Bucket=bucket, Key=key)
        digest = hashlib.sha256()
        observed_bytes = 0
        body = response["Body"]
        try:
            with temporary.open("xb") as output:
                for chunk in iter(lambda: body.read(8 * 1024 * 1024), b""):
                    output.write(chunk)
                    digest.update(chunk)
                    observed_bytes += len(chunk)
        finally:
            body.close()
        if observed_bytes != expected_bytes or digest.hexdigest() != expected_sha256:
            temporary.unlink(missing_ok=True)
            raise ValueError(f"download identity mismatch: {uri}")
        temporary.rename(destination)
        return "downloaded"

    def put_file_no_overwrite(self, path: Path, uri: str) -> ObjectRecord:
        from botocore.exceptions import ClientError

        bucket, key = split_s3_uri(uri)
        size = path.stat().st_size
        digest = file_sha256(path)
        head = self._head(bucket, key)
        action = "skipped-valid-existing"
        if head is None:
            content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            with path.open("rb") as source:
                try:
                    self.client.put_object(
                        Bucket=bucket,
                        Key=key,
                        Body=source,
                        ContentLength=size,
                        ContentType=content_type,
                        Metadata={"sha256": digest},
                        IfNoneMatch="*",
                    )
                except ClientError as error:
                    code = str(error.response.get("Error", {}).get("Code", ""))
                    if code not in {"PreconditionFailed", "412"}:
                        raise
            action = "uploaded"
        else:
            remote_size = int(head["ContentLength"])
            remote_digest = (head.get("Metadata") or {}).get("sha256")
            if remote_size != size or (remote_digest is not None and remote_digest != digest):
                raise FileExistsError(f"S3 collision will not be overwritten: {uri}")
        record = self.verify(uri, expected_bytes=size, expected_sha256=digest)
        return ObjectRecord(**{**record.__dict__, "action": action})

    def publish_sample(self, sample_dir: Path, prefix: str) -> tuple[ObjectRecord, ...]:
        if not prefix.endswith("/"):
            raise ValueError("S3 prefix must end with /")
        return tuple(
            self.put_file_no_overwrite(
                sample_dir / filename,
                f"{prefix}{sample_dir.name}/{filename}",
            )
            for filename in (
                "input_video.mp4",
                "target_video.mp4",
                "prompt.txt",
                "metadata.json",
            )
        )
