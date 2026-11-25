"""Exact-version range reads for stored members of RefVideo-6M ZIP shards."""

from __future__ import annotations

import binascii
import hashlib
import struct
import time
from pathlib import Path

from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from .config import BUCKET, REGION
from .inventory import Archive, Member

CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=120,
    max_pool_connections=128,
    retries={"max_attempts": 10, "mode": "standard"},
)
LOCAL_HEADER = struct.Struct("<IHHHHHIIIHH")
LOCAL_SIGNATURE = 0x04034B50


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class RefVideoSource:
    def __init__(self, client) -> None:
        self.client = client

    def _range(self, archive: Archive, start: int, end: int) -> bytes:
        if start < 0 or end < start or end >= archive.size:
            raise ValueError("Task 444 ZIP range is outside the bound archive")
        last_error: Exception | None = None
        for attempt in range(5):
            body = None
            try:
                response = self.client.get_object(
                    Bucket=BUCKET,
                    Key=archive.key,
                    VersionId=archive.version_id,
                    Range=f"bytes={start}-{end}",
                )
                body = response["Body"]
                payload = body.read()
                if len(payload) != end - start + 1:
                    raise ValueError("short Task 444 ZIP range read")
                return payload
            except (BotoCoreError, ClientError, OSError, ValueError) as error:
                last_error = error
                if attempt + 1 < 5:
                    time.sleep(2**attempt)
            finally:
                if body is not None:
                    body.close()
        raise RuntimeError("Task 444 ZIP range read failed") from last_error

    def download_member(
        self, archive: Archive, member: Member, destination: Path
    ) -> str:
        header = self._range(
            archive, member.header_offset, member.header_offset + LOCAL_HEADER.size - 1
        )
        (
            signature,
            _version,
            flags,
            compression,
            _mtime,
            _mdate,
            crc32,
            compressed_size,
            uncompressed_size,
            name_length,
            extra_length,
        ) = LOCAL_HEADER.unpack(header)
        if signature != LOCAL_SIGNATURE or flags & 0x1 or compression != 0:
            raise ValueError("Task 444 requires unencrypted ZIP_STORED members")
        if (
            compressed_size != member.size
            or uncompressed_size != member.size
            or crc32 != member.crc32
        ):
            raise ValueError("Task 444 ZIP local header differs from inventory")
        data_offset = (
            member.header_offset + LOCAL_HEADER.size + name_length + extra_length
        )
        remaining = member.size
        observed = 0
        digest = hashlib.sha256()
        crc = 0
        with destination.open("xb") as output:
            while remaining:
                count = min(8 * 1024 * 1024, remaining)
                payload = self._range(
                    archive,
                    data_offset + observed,
                    data_offset + observed + count - 1,
                )
                output.write(payload)
                digest.update(payload)
                crc = binascii.crc32(payload, crc)
                observed += len(payload)
                remaining -= len(payload)
        if observed != member.size or crc & 0xFFFFFFFF != member.crc32:
            raise ValueError("Task 444 ZIP member byte/CRC identity differs")
        return digest.hexdigest()


def make_s3_client(*, profile: str | None = None, region: str = REGION):
    import boto3

    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client("s3", config=CLIENT_CONFIG)


__all__ = ["RefVideoSource", "make_s3_client", "sha256_file"]
