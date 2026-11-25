"""Read-only local-directory or S3-prefix object access."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


@dataclass(frozen=True)
class ObjectReceipt:
    relative_path: str
    byte_count: int
    sha256: str
    version_id: str | None
    etag: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "relative_path": self.relative_path,
            "byte_count": self.byte_count,
            "sha256": self.sha256,
            "version_id": self.version_id,
            "etag": self.etag,
        }


class ObjectStore:
    def __init__(self, root: str | Path):
        self.root_text = str(root).rstrip("/")
        parsed = urlparse(self.root_text)
        self.is_s3 = parsed.scheme == "s3"
        if parsed.scheme not in {"", "s3"}:
            raise ValueError("Raw root must be a local path or s3:// prefix")
        self.bucket = parsed.netloc if self.is_s3 else None
        self.prefix = parsed.path.lstrip("/").rstrip("/") if self.is_s3 else None
        self.local_root = None if self.is_s3 else Path(self.root_text)
        self._client = None

    @property
    def client(self):
        if not self.is_s3:
            raise ValueError("local ObjectStore has no S3 client")
        if self._client is None:
            import boto3
            from botocore.config import Config

            self._client = boto3.client(
                "s3",
                config=Config(
                    max_pool_connections=64,
                    retries={"max_attempts": 10, "mode": "adaptive"},
                ),
            )
        return self._client

    def _key(self, relative_path: str) -> str:
        clean = relative_path.lstrip("/")
        return f"{self.prefix}/{clean}" if self.prefix else clean

    def read_bytes(self, relative_path: str) -> tuple[bytes, dict[str, str | None]]:
        if self.is_s3:
            response = self.client.get_object(
                Bucket=self.bucket,
                Key=self._key(relative_path),
            )
            data = response["Body"].read()
            return data, {
                "version_id": response.get("VersionId"),
                "etag": str(response.get("ETag", "")).strip('"') or None,
            }
        assert self.local_root is not None
        return (self.local_root / relative_path).read_bytes(), {
            "version_id": None,
            "etag": None,
        }

    def uri(self, relative_path: str) -> str:
        clean = relative_path.lstrip("/")
        if self.is_s3:
            return f"s3://{self.bucket}/{self._key(clean)}"
        assert self.local_root is not None
        return str((self.local_root / clean).resolve())
