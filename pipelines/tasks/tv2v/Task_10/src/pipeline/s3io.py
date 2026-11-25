"""Small S3 helpers, including seekable ranged reads for large ZIP archives."""

from __future__ import annotations

import io
from pathlib import Path
from urllib.parse import urlparse

import boto3


def split_s3_uri(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc:
        raise ValueError(f"not an S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def make_s3_client(profile: str | None, region: str):
    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client("s3")


class S3RangeReader(io.RawIOBase):
    """Seekable S3 object reader with a single-block cache.

    This is intended for ZIP central-directory and selected-member access. Uncompressed TAR files
    should be downloaded to local scratch first because TAR has no random-access index.
    """

    def __init__(self, client, bucket: str, key: str, block_size: int = 8 << 20):
        self.client = client
        self.bucket = bucket
        self.key = key
        self.size = int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
        self.position = 0
        self.block_size = block_size
        self.block_start = -1
        self.block = b""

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

    def _load_block(self, position: int) -> None:
        start = (position // self.block_size) * self.block_size
        end = min(self.size - 1, start + self.block_size - 1)
        self.block = self.client.get_object(
            Bucket=self.bucket,
            Key=self.key,
            Range=f"bytes={start}-{end}",
        )["Body"].read()
        self.block_start = start

    def readinto(self, buffer) -> int:
        if self.position >= self.size:
            return 0
        requested = len(buffer)
        written = 0
        while written < requested and self.position < self.size:
            block_end = self.block_start + len(self.block)
            if not (self.block_start <= self.position < block_end):
                self._load_block(self.position)
                block_end = self.block_start + len(self.block)
            offset = self.position - self.block_start
            amount = min(requested - written, block_end - self.position)
            buffer[written : written + amount] = self.block[offset : offset + amount]
            self.position += amount
            written += amount
        return written


def open_s3_object_reader(client, uri: str, *, block_size: int = 8 << 20) -> io.BufferedReader:
    bucket, key = split_s3_uri(uri)
    return io.BufferedReader(
        S3RangeReader(client, bucket, key, block_size=block_size),
        buffer_size=block_size,
    )


def open_s3_zip_reader(client, uri: str) -> io.BufferedReader:
    return open_s3_object_reader(client, uri)


def download_if_needed(client, uri: str, destination: Path) -> Path:
    bucket, key = split_s3_uri(uri)
    expected = int(client.head_object(Bucket=bucket, Key=key)["ContentLength"])
    destination = Path(destination)
    if destination.is_file() and destination.stat().st_size == expected:
        return destination
    if destination.exists():
        raise ValueError(
            f"cached object has wrong size; move it aside before retrying: {destination}"
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".partial")
    if temporary.exists():
        raise ValueError(
            f"partial download already exists; inspect or move it aside before retrying: {temporary}"
        )
    client.download_file(bucket, key, str(temporary))
    if temporary.stat().st_size != expected:
        raise ValueError(f"downloaded size mismatch for {uri}")
    temporary.replace(destination)
    return destination


def list_prefix_files(client, uri: str) -> list[str]:
    bucket, prefix = split_s3_uri(uri.rstrip("/") + "/")
    paginator = client.get_paginator("list_objects_v2")
    keys: list[str] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix):
        keys.extend(item["Key"] for item in page.get("Contents", []))
    return keys


def upload_directory(client, local_dir: Path, destination_uri: str) -> None:
    bucket, prefix = split_s3_uri(destination_uri.rstrip("/") + "/")
    for path in sorted(Path(local_dir).iterdir()):
        if path.is_file():
            client.upload_file(str(path), bucket, prefix + path.name)
