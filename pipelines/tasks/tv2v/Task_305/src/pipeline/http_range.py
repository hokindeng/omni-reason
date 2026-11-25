"""Seekable, bounded HTTP Range access for large immutable source objects."""

from __future__ import annotations

import io
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

import requests


def _etag(value: str | None) -> str:
    return (value or "").strip().strip('"')


@dataclass(frozen=True)
class HTTPObjectIdentity:
    url: str
    size: int
    etag: str
    last_modified: str
    static_large_object: bool = False


def probe_http_object(
    url: str,
    *,
    expected_size: int | None = None,
    session: requests.Session | None = None,
    timeout_seconds: int = 60,
) -> HTTPObjectIdentity:
    client = session or requests.Session()
    try:
        response = client.head(url, allow_redirects=True, timeout=timeout_seconds)
        response.raise_for_status()
        try:
            size = int(response.headers["Content-Length"])
        except (KeyError, TypeError, ValueError) as error:
            raise OSError("HTTP source has no valid Content-Length") from error
        if size <= 0:
            raise OSError("HTTP source Content-Length must be positive")
        if expected_size is not None and size != expected_size:
            raise OSError(
                f"HTTP source size mismatch: expected {expected_size}, observed {size}"
            )
        if response.headers.get("Accept-Ranges", "").lower() != "bytes":
            raise OSError("HTTP source does not advertise byte ranges")
        etag = _etag(response.headers.get("ETag"))
        if not etag:
            raise OSError("HTTP source has no stable ETag")
        static_large_object = response.headers.get(
            "X-Static-Large-Object", ""
        ).lower()
        if static_large_object not in {"", "true", "false"}:
            raise OSError("HTTP source has an invalid static-large-object marker")
        return HTTPObjectIdentity(
            url=response.url,
            size=size,
            etag=etag,
            last_modified=response.headers.get("Last-Modified", ""),
            static_large_object=static_large_object == "true",
        )
    finally:
        if session is None:
            client.close()


class HTTPRangeReader(io.RawIOBase):
    """Read-only seekable stream backed by validated fixed-size byte ranges."""

    def __init__(
        self,
        identity: HTTPObjectIdentity,
        *,
        session: requests.Session | None = None,
        block_size: int = 1024 * 1024,
        cache_blocks: int = 8,
        timeout_seconds: int = 120,
    ) -> None:
        super().__init__()
        if block_size < 64 * 1024:
            raise ValueError("block_size must be at least 64 KiB")
        if cache_blocks < 1:
            raise ValueError("cache_blocks must be positive")
        self.identity = identity
        self.block_size = block_size
        self.cache_blocks = cache_blocks
        self.timeout_seconds = timeout_seconds
        self._session = session or requests.Session()
        self._owns_session = session is None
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
        response = self._session.get(
            self.identity.url,
            headers={"Range": f"bytes={start}-{stop}"},
            allow_redirects=True,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        if response.status_code != 206:
            raise OSError(f"HTTP source ignored byte range: {response.status_code}")
        expected_range = f"bytes {start}-{stop}/{self.identity.size}"
        if response.headers.get("Content-Range") != expected_range:
            raise OSError("HTTP source returned a mismatched Content-Range")
        observed_etag = _etag(response.headers.get("ETag"))
        if observed_etag and observed_etag != self.identity.etag:
            raise OSError("HTTP source ETag changed during ranged read")
        payload = response.content
        if len(payload) != stop - start + 1:
            raise OSError("HTTP source returned a truncated byte range")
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
                raise OSError("HTTP range cache could not satisfy read")
            view[copied : copied + count] = block[offset : offset + count]
            copied += count
            self._position += count
        return copied

    def close(self) -> None:
        self._cache.clear()
        if self._owns_session:
            self._session.close()
        super().close()
