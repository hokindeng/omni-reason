"""Seekable, read-only S3 object access for large ZIP archives.

The reader intentionally implements only the file operations needed by
``zipfile.ZipFile``.  It uses bounded Range GETs and never writes to S3 or to
local disk.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class S3ObjectIdentity:
    bucket: str
    key: str
    size_bytes: int
    version_id: str | None

    @property
    def uri(self) -> str:
        return f"s3://{self.bucket}/{self.key}"


def parse_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if (
        parsed.scheme != "s3"
        or not parsed.netloc
        or not parsed.path
        or parsed.params
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError("S3 URI must have the form s3://bucket/key")
    key = parsed.path.lstrip("/")
    if not key:
        raise ValueError("S3 URI key must be non-empty")
    return parsed.netloc, key


class S3RangeReader(io.RawIOBase):
    """Expose one immutable S3 object as a seekable binary reader."""

    def __init__(
        self,
        client: object,
        *,
        bucket: str,
        key: str,
        version_id: str | None = None,
        expected_size: int | None = None,
        read_ahead_bytes: int = 256 * 1024,
    ) -> None:
        super().__init__()
        if not bucket or not key:
            raise ValueError("bucket and key must be non-empty")
        if expected_size is not None and expected_size < 1:
            raise ValueError("expected_size must be positive")
        if read_ahead_bytes < 1:
            raise ValueError("read_ahead_bytes must be positive")
        self._client = client
        self._bucket = bucket
        self._key = key
        self._version_id = version_id
        self._read_ahead_bytes = read_ahead_bytes
        head_args: dict[str, object] = {"Bucket": bucket, "Key": key}
        if version_id is not None:
            head_args["VersionId"] = version_id
        response = client.head_object(**head_args)  # type: ignore[attr-defined]
        size = response.get("ContentLength")
        if isinstance(size, bool) or not isinstance(size, int) or size < 1:
            raise ValueError("S3 head_object returned an invalid ContentLength")
        observed_version = response.get("VersionId")
        if version_id is not None and observed_version != version_id:
            raise ValueError("S3 object VersionId differs from the requested version")
        if expected_size is not None and size != expected_size:
            raise ValueError("S3 object size differs from expected_size")
        self.identity = S3ObjectIdentity(
            bucket=bucket,
            key=key,
            size_bytes=size,
            version_id=(
                observed_version if isinstance(observed_version, str) else None
            ),
        )
        self._position = 0
        self._buffer_start = 0
        self._buffer = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        self._checkClosed()
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._checkClosed()
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self.identity.size_bytes + offset
        else:
            raise ValueError("invalid whence")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return position

    def read(self, size: int = -1) -> bytes:
        self._checkClosed()
        remaining = self.identity.size_bytes - self._position
        if remaining <= 0 or size == 0:
            return b""
        requested = remaining if size is None or size < 0 else min(size, remaining)
        if requested <= 0:
            return b""
        buffer_end = self._buffer_start + len(self._buffer)
        if self._buffer_start <= self._position < buffer_end:
            offset = self._position - self._buffer_start
            available = len(self._buffer) - offset
            if available >= requested:
                payload = self._buffer[offset : offset + requested]
                self._position += len(payload)
                return payload
        fetch_size = min(remaining, max(requested, self._read_ahead_bytes))
        end = self._position + fetch_size - 1
        request: dict[str, object] = {
            "Bucket": self._bucket,
            "Key": self._key,
            "Range": f"bytes={self._position}-{end}",
        }
        if self._version_id is not None:
            request["VersionId"] = self._version_id
        response = self._client.get_object(**request)  # type: ignore[attr-defined]
        body = response["Body"]
        try:
            fetched = body.read()
        finally:
            close = getattr(body, "close", None)
            if callable(close):
                close()
        if not isinstance(fetched, bytes) or len(fetched) != fetch_size:
            raise OSError("S3 Range GET returned an unexpected byte count")
        self._buffer_start = self._position
        self._buffer = fetched
        payload = fetched[:requested]
        self._position += len(payload)
        return payload

    def readinto(self, buffer: bytearray | memoryview) -> int:
        payload = self.read(len(buffer))
        buffer[: len(payload)] = payload
        return len(payload)
