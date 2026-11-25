"""Version-bound byte-range reader for a tar archive stored in S3."""
from __future__ import annotations

import csv
import gzip
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse

from botocore.exceptions import BotoCoreError


@dataclass(frozen=True)
class TarMember:
    path: str
    offset_data: int
    size: int
    type: str


def load_tar_index(path: Path) -> dict[str, TarMember]:
    opener = gzip.open if path.suffix == ".gz" else open
    members: dict[str, TarMember] = {}
    with opener(path, "rt", encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if reader.fieldnames != ["path", "offset_data", "size", "type"]:
            raise ValueError("KAIST tar index has an unsupported header")
        for row in reader:
            name = row["path"]
            if not name or name in members:
                raise ValueError(f"duplicate or empty KAIST tar member: {name!r}")
            offset = int(row["offset_data"])
            size = int(row["size"])
            if min(offset, size) < 0:
                raise ValueError(f"negative KAIST tar range: {name}")
            members[name] = TarMember(name, offset, size, row["type"])
    if not members:
        raise ValueError("KAIST tar index is empty")
    return members


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class S3IndexedTar:
    """Read named members without downloading the 39 GB uncompressed tar."""

    def __init__(
        self,
        client,
        uri: str,
        index_path: Path,
        *,
        expected_size: int,
        expected_version_id: str,
        expected_index_sha256: str,
    ):
        parsed = urlparse(uri)
        if parsed.scheme != "s3" or not parsed.netloc:
            raise ValueError(f"invalid S3 URI: {uri}")
        self.client = client
        self.bucket = parsed.netloc
        self.key = parsed.path.lstrip("/")
        self.version_id = expected_version_id
        observed = client.head_object(
            Bucket=self.bucket,
            Key=self.key,
            VersionId=self.version_id,
        )
        if int(observed["ContentLength"]) != expected_size:
            raise ValueError("KAIST archive size differs from the frozen source contract")
        if observed.get("VersionId") != self.version_id:
            raise ValueError("KAIST archive VersionId differs from the frozen source contract")
        if sha256_path(index_path) != expected_index_sha256:
            raise ValueError("KAIST tar index digest differs from the frozen source contract")
        self.members = load_tar_index(index_path)
        archive_end = max(
            member.offset_data + member.size for member in self.members.values()
        )
        if archive_end > expected_size:
            raise ValueError("KAIST tar index points beyond the frozen archive")

    def names(self) -> tuple[str, ...]:
        return tuple(self.members)

    def read(self, name: str) -> bytes:
        member = self.members.get(name)
        if member is None or member.type not in {"0", ""}:
            raise KeyError(f"KAIST regular-file member is absent: {name}")
        if member.size == 0:
            return b""
        end = member.offset_data + member.size - 1
        payload = None
        for attempt in range(5):
            try:
                payload = self.client.get_object(
                    Bucket=self.bucket,
                    Key=self.key,
                    VersionId=self.version_id,
                    Range=f"bytes={member.offset_data}-{end}",
                )["Body"].read()
                break
            except BotoCoreError:
                if attempt == 4:
                    raise
                time.sleep(0.25 * (2 ** attempt))
        if payload is None:
            raise RuntimeError(f"KAIST S3 range read did not return: {name}")
        if len(payload) != member.size:
            raise ValueError(f"short KAIST S3 range read: {name}")
        return payload

    def read_many(self, names: tuple[str, ...], *, workers: int = 8) -> dict[str, bytes]:
        if len(set(names)) != len(names):
            raise ValueError("KAIST batch range read contains duplicate member names")
        with ThreadPoolExecutor(max_workers=workers) as executor:
            payloads = executor.map(self.read, names)
            return dict(zip(names, payloads, strict=True))
