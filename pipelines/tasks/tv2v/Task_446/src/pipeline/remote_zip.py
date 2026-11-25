"""Seekable exact-VersionId S3 access for source-native ZIP archives."""

from __future__ import annotations

import io
import time
from typing import Any


class S3RangeReader(io.RawIOBase):
    def __init__(self, client: Any, *, bucket: str, key: str, version_id: str, size: int,
                 attempts: int = 6, read_ahead_bytes: int = 4 * 1024 * 1024) -> None:
        if not version_id or size <= 0 or read_ahead_bytes <= 0:
            raise ValueError("version_id, size, and read_ahead_bytes must be valid")
        self.client, self.bucket, self.key = client, bucket, key
        self.version_id, self.size = version_id, size
        self.attempts, self.read_ahead_bytes = attempts, read_ahead_bytes
        self.position, self.buffer_start, self.buffer = 0, 0, b""

    def readable(self) -> bool: return True
    def seekable(self) -> bool: return True
    def tell(self) -> int: return self.position

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        position = offset if whence == io.SEEK_SET else self.position + offset if whence == io.SEEK_CUR else self.size + offset if whence == io.SEEK_END else None
        if position is None or position < 0:
            raise ValueError("invalid seek")
        self.position = position
        return position

    def read(self, length: int = -1) -> bytes:
        if self.position >= self.size or length == 0:
            return b""
        remaining = self.size - self.position
        requested = remaining if length is None or length < 0 else min(length, remaining)
        buffer_end = self.buffer_start + len(self.buffer)
        if self.buffer_start <= self.position < buffer_end:
            offset = self.position - self.buffer_start
            if len(self.buffer) - offset >= requested:
                payload = self.buffer[offset:offset + requested]
                self.position += len(payload)
                return payload
        fetch_size = min(remaining, max(requested, self.read_ahead_bytes))
        start, end = self.position, self.position + fetch_size - 1
        request = {"Bucket": self.bucket, "Key": self.key, "VersionId": self.version_id,
                   "Range": f"bytes={start}-{end}"}
        for attempt in range(self.attempts):
            try:
                response = self.client.get_object(**request)
                body = response["Body"]
                try:
                    fetched = body.read()
                finally:
                    body.close()
                if len(fetched) != fetch_size:
                    raise IOError(f"short S3 range read for {self.key}")
                self.buffer_start, self.buffer = start, fetched
                payload = fetched[:requested]
                self.position += len(payload)
                return payload
            except Exception:
                if attempt + 1 == self.attempts:
                    raise
                time.sleep(0.2 * (2 ** attempt))
        raise AssertionError("unreachable")

    def readinto(self, buffer: bytearray | memoryview) -> int:
        payload = self.read(len(buffer))
        buffer[:len(payload)] = payload
        return len(payload)
