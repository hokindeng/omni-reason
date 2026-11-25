"""Read an immutable S3 ZIP through exact-version byte ranges."""

from __future__ import annotations

import io
import time
from typing import Any


class S3RangeReader(io.RawIOBase):
    """Seekable exact-VersionId S3 reader suitable for ``zipfile.ZipFile``."""

    def __init__(
        self,
        client: Any,
        *,
        bucket: str,
        key: str,
        version_id: str,
        size: int,
        attempts: int = 6,
    ) -> None:
        if not version_id:
            raise ValueError("version_id must be non-empty")
        if size <= 0:
            raise ValueError("size must be positive")
        self.client = client
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        self.size = size
        self.attempts = attempts
        self.position = 0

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
        if self.position >= self.size:
            return b""
        end = self.size - 1 if length is None or length < 0 else min(
            self.size - 1, self.position + length - 1
        )
        if end < self.position:
            return b""
        start = self.position
        request = {
            "Bucket": self.bucket,
            "Key": self.key,
            "VersionId": self.version_id,
            "Range": f"bytes={start}-{end}",
        }
        for attempt in range(self.attempts):
            try:
                payload = self.client.get_object(**request)["Body"].read()
                expected = end - start + 1
                if len(payload) != expected:
                    raise IOError(
                        f"short S3 range read for {self.key}: "
                        f"expected {expected}, observed {len(payload)}"
                    )
                self.position += len(payload)
                return payload
            except Exception:
                if attempt + 1 == self.attempts:
                    raise
                time.sleep(0.2 * (2**attempt))
        raise AssertionError("unreachable")
