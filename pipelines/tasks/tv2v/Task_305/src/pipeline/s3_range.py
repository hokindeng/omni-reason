"""Seekable, immutable ranged reads from one exact versioned S3 object."""

from __future__ import annotations

import io
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any


def _etag(value: str | None) -> str:
    return (value or "").strip().strip('"')


@dataclass(frozen=True)
class S3ObjectIdentity:
    bucket: str
    key: str
    version_id: str
    size: int
    etag: str


def probe_s3_object(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_size: int | None = None,
) -> S3ObjectIdentity:
    head = client.head_object(Bucket=bucket, Key=key, VersionId=version_id)
    size = head.get("ContentLength")
    observed_version = head.get("VersionId")
    etag = _etag(head.get("ETag"))
    if not isinstance(size, int) or size <= 0:
        raise OSError("S3 object has no valid positive ContentLength")
    if expected_size is not None and size != expected_size:
        raise OSError(
            f"S3 object size mismatch: expected {expected_size}, observed {size}"
        )
    if observed_version != version_id:
        raise OSError("S3 returned a different object version")
    if not etag:
        raise OSError("S3 object has no stable ETag")
    return S3ObjectIdentity(
        bucket=bucket,
        key=key,
        version_id=version_id,
        size=size,
        etag=etag,
    )


class S3RangeReader(io.RawIOBase):
    """Read-only seekable stream bound to one S3 VersionId."""

    def __init__(
        self,
        client: Any,
        identity: S3ObjectIdentity,
        *,
        block_size: int = 1024 * 1024,
        cache_blocks: int = 8,
    ) -> None:
        super().__init__()
        if block_size < 64 * 1024:
            raise ValueError("block_size must be at least 64 KiB")
        if cache_blocks < 1:
            raise ValueError("cache_blocks must be positive")
        self.client = client
        self.identity = identity
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self._position = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self.request_count = 0
        self.bytes_downloaded = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self._position + offset
        elif whence == io.SEEK_END:
            position = self.identity.size + offset
        else:
            raise ValueError("invalid seek mode")
        if position < 0:
            raise ValueError("negative seek position")
        self._position = position
        return position

    def _read_block(self, block_index: int) -> bytes:
        cached = self._cache.pop(block_index, None)
        if cached is not None:
            self._cache[block_index] = cached
            return cached
        start = block_index * self.block_size
        if start >= self.identity.size:
            return b""
        stop = min(self.identity.size, start + self.block_size) - 1
        response = self.client.get_object(
            Bucket=self.identity.bucket,
            Key=self.identity.key,
            VersionId=self.identity.version_id,
            Range=f"bytes={start}-{stop}",
        )
        body = response["Body"]
        try:
            payload = body.read()
        finally:
            body.close()
        expected_range = f"bytes {start}-{stop}/{self.identity.size}"
        if response.get("ContentRange") != expected_range:
            raise OSError("S3 returned a mismatched ContentRange")
        if response.get("VersionId") != self.identity.version_id:
            raise OSError("S3 ranged read returned a different object version")
        if _etag(response.get("ETag")) != self.identity.etag:
            raise OSError("S3 object ETag changed during ranged read")
        if response.get("ContentLength") != len(payload):
            raise OSError("S3 ranged read ContentLength is inconsistent")
        if len(payload) != stop - start + 1:
            raise OSError("S3 returned a truncated byte range")
        self.request_count += 1
        self.bytes_downloaded += len(payload)
        self._cache[block_index] = payload
        while len(self._cache) > self.cache_blocks:
            self._cache.popitem(last=False)
        return payload

    def readinto(self, target: Any) -> int:
        view = memoryview(target).cast("B")
        if self._position >= self.identity.size or len(view) == 0:
            return 0
        requested = min(len(view), self.identity.size - self._position)
        copied = 0
        while copied < requested:
            block_index = self._position // self.block_size
            block = self._read_block(block_index)
            offset = self._position % self.block_size
            count = min(requested - copied, len(block) - offset)
            if count <= 0:
                raise OSError("S3 range cache could not satisfy read")
            view[copied : copied + count] = block[offset : offset + count]
            copied += count
            self._position += count
        return copied

    def close(self) -> None:
        self._cache.clear()
        super().close()
