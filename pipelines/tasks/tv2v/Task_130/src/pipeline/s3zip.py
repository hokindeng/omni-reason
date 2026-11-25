"""Seekable cached S3 object reader for bounded ZIP member access."""
from __future__ import annotations

import hashlib
import io
import os
import time
from collections import OrderedDict
from pathlib import Path


class S3RangeFile(io.RawIOBase):
    def __init__(
        self,
        client,
        bucket: str,
        key: str,
        cache_root: Path,
        *,
        expected_size: int,
        block_size: int = 8 << 20,
        max_memory_blocks: int = 16,
    ) -> None:
        self.client = client
        self.bucket = bucket
        self.key = key
        self.block_size = block_size
        self.max_memory_blocks = max_memory_blocks
        observed_size = int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
        if observed_size != expected_size:
            raise ValueError(
                f"canonical Raw object size mismatch for s3://{bucket}/{key}: "
                f"expected {expected_size}, observed {observed_size}"
            )
        self.size = observed_size
        self.position = 0
        self.memory_cache: OrderedDict[int, bytes] = OrderedDict()
        object_id = hashlib.sha256(
            f"{bucket}/{key}/size={self.size}/block={block_size}".encode()
        ).hexdigest()
        self.disk_cache = Path(cache_root) / object_id
        self.disk_cache.mkdir(parents=True, exist_ok=True)

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.position

    def seek(self, offset: int, whence: int = os.SEEK_SET) -> int:
        if whence == os.SEEK_SET:
            new_position = offset
        elif whence == os.SEEK_CUR:
            new_position = self.position + offset
        elif whence == os.SEEK_END:
            new_position = self.size + offset
        else:
            raise ValueError(f"invalid seek mode: {whence}")
        if new_position < 0:
            raise ValueError("negative seek position")
        self.position = min(new_position, self.size)
        return self.position

    def _block(self, block_index: int) -> bytes:
        if block_index in self.memory_cache:
            payload = self.memory_cache.pop(block_index)
            self.memory_cache[block_index] = payload
            return payload
        start = block_index * self.block_size
        expected = min(self.block_size, self.size - start)
        cache_path = self.disk_cache / f"{block_index:012d}.bin"
        if cache_path.is_file() and cache_path.stat().st_size == expected:
            payload = cache_path.read_bytes()
        else:
            end = start + expected - 1
            for attempt in range(6):
                try:
                    payload = self.client.get_object(
                        Bucket=self.bucket,
                        Key=self.key,
                        Range=f"bytes={start}-{end}",
                    )["Body"].read()
                    if len(payload) != expected:
                        raise OSError(
                            f"short range read for {self.key}: expected {expected}, "
                            f"received {len(payload)}"
                        )
                    break
                except Exception:
                    if attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 15))
            temporary = cache_path.with_suffix(".tmp")
            temporary.write_bytes(payload)
            os.replace(temporary, cache_path)
        self.memory_cache[block_index] = payload
        while len(self.memory_cache) > self.max_memory_blocks:
            self.memory_cache.popitem(last=False)
        return payload

    def read(self, size: int = -1) -> bytes:
        if self.position >= self.size:
            return b""
        if size is None or size < 0:
            size = self.size - self.position
        remaining = min(size, self.size - self.position)
        pieces: list[bytes] = []
        while remaining:
            block_index = self.position // self.block_size
            block_offset = self.position % self.block_size
            block = self._block(block_index)
            take = min(remaining, len(block) - block_offset)
            if take <= 0:
                break
            pieces.append(block[block_offset:block_offset + take])
            self.position += take
            remaining -= take
        return b"".join(pieces)

    def readinto(self, buffer) -> int:
        payload = self.read(len(buffer))
        buffer[:len(payload)] = payload
        return len(payload)
