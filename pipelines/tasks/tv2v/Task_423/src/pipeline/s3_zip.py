"""Seekable, bounded-cache reader for ZIP archives stored in S3."""
from __future__ import annotations

import io
import time
from collections import OrderedDict
from urllib.parse import urlparse

from botocore.exceptions import BotoCoreError


class S3RangeReader(io.RawIOBase):
    def __init__(
        self,
        client,
        bucket: str,
        key: str,
        *,
        version_id: str | None = None,
        block_size: int = 8 * 1024 * 1024,
    ):
        self.client = client
        self.bucket = bucket
        self.key = key
        self.version_id = version_id
        request = {"Bucket": bucket, "Key": key}
        if version_id is not None:
            request["VersionId"] = version_id
        self.head = client.head_object(**request)
        self.size = int(self.head["ContentLength"])
        self.block_size = block_size
        self.position = 0
        self.cache: OrderedDict[int, bytes] = OrderedDict()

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
            raise ValueError(f"invalid whence: {whence}")
        if position < 0:
            raise ValueError("negative seek position")
        self.position = min(position, self.size)
        return self.position

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_size
        end = min(self.size, start + self.block_size) - 1
        request = {
            "Bucket": self.bucket,
            "Key": self.key,
            "Range": f"bytes={start}-{end}",
        }
        if self.version_id is not None:
            request["VersionId"] = self.version_id
        expected_length = end - start + 1
        last_error: Exception | None = None
        for attempt in range(4):
            body = None
            try:
                body = self.client.get_object(**request)["Body"]
                payload = body.read()
                if len(payload) != expected_length:
                    raise OSError(
                        f"short S3 range read for block {index}: "
                        f"expected {expected_length} bytes, got {len(payload)}"
                    )
                break
            except (BotoCoreError, OSError) as error:
                last_error = error
                if attempt == 3:
                    raise
                time.sleep(0.25 * (2**attempt))
            finally:
                if body is not None:
                    body.close()
        else:  # pragma: no cover - the final attempt always returns or raises
            raise RuntimeError("S3 range read retry loop exhausted") from last_error
        self.cache[index] = payload
        while len(self.cache) > 4:
            self.cache.popitem(last=False)
        return payload

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        remaining = self.size - self.position if size is None or size < 0 else min(size, self.size - self.position)
        chunks = []
        while remaining:
            index, within = divmod(self.position, self.block_size)
            block = self._block(index)
            take = min(remaining, len(block) - within)
            if take <= 0:
                break
            chunks.append(block[within:within + take])
            self.position += take
            remaining -= take
        return b"".join(chunks)

    def readinto(self, buffer) -> int:
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)


def reader_for_uri(client, uri: str, *, version_id: str | None = None) -> S3RangeReader:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"invalid S3 URI: {uri}")
    return S3RangeReader(
        client,
        parsed.netloc,
        parsed.path.lstrip("/"),
        version_id=version_id,
    )
