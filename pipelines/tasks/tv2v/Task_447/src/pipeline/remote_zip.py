"""Seekable exact-VersionId S3 access for source-native ZIP archives."""

from __future__ import annotations

import io
import time
from typing import Any


class S3RangeReader(io.RawIOBase):
    def __init__(
        self,
        client: Any,
        *,
        bucket: str,
        key: str,
        version_id: str,
        size: int,
        attempts: int = 6,
        read_ahead_bytes: int = 256 * 1024,
    ) -> None:
        if not version_id or size <= 0 or read_ahead_bytes <= 0:
            raise ValueError("version_id, size, and read_ahead_bytes must be valid")
        self.client = client
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.size = size
        self.attempts = attempts
        self.read_ahead_bytes = read_ahead_bytes
        self.position = 0
        self.buffer_start = 0
        self.buffer = b""

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            position = offset
        elif whence == io.SEEK_CUR:
            position = self.position + offset
        elif whence == io.SEEK_END:
            position = self.size + offset
        else:
            raise ValueError(f"unsupported whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = position
        return position

    def read(self, length: int = -1) -> bytes:
        if self.position >= self.size or length == 0:
            return b""
        remaining = self.size - self.position
        requested = (
            remaining if length is None or length < 0 else min(length, remaining)
        )
        buffer_end = self.buffer_start + len(self.buffer)
        if self.buffer_start <= self.position < buffer_end:
            offset = self.position - self.buffer_start
            available = len(self.buffer) - offset
            if available >= requested:
                payload = self.buffer[offset : offset + requested]
                self.position += len(payload)
                return payload
        fetch_size = min(remaining, max(requested, self.read_ahead_bytes))
        start = self.position
        end = start + fetch_size - 1
        request = {
            "Bucket": self.bucket,
            "Key": self.key,
            "VersionId": self.version_id,
            "Range": f"bytes={start}-{end}",
        }
        for attempt in range(self.attempts):
            try:
                response = self.client.get_object(**request)
                body = response["Body"]
                try:
                    fetched = body.read()
                finally:
                    body.close()
                if len(fetched) != fetch_size:
                    raise OSError(f"short S3 range read for {self.key}")
                self.buffer_start = start
                self.buffer = fetched
                payload = fetched[:requested]
                self.position += len(payload)
                return payload
            except Exception:
                if attempt + 1 == self.attempts:
                    raise
                time.sleep(0.2 * (2**attempt))
        raise AssertionError("unreachable")

    def readinto(self, buffer: bytearray | memoryview) -> int:
        payload = self.read(len(buffer))
        buffer[: len(payload)] = payload
        return len(payload)
