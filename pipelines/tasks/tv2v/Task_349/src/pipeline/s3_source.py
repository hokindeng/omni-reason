"""Version-bound S3 reads for ReCo configs and uncompressed tar members."""

from __future__ import annotations

import hashlib
import time
from pathlib import Path

from botocore.config import Config

from .config import BUCKET, REGION
from .inventory import Member, SourceInventory


CLIENT_CONFIG = Config(
    connect_timeout=30,
    read_timeout=120,
    max_pool_connections=64,
    retries={"max_attempts": 10, "mode": "standard"},
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


class ReCoSource:
    def __init__(
        self,
        client,
        inventory: SourceInventory,
        *,
        config_cache_dir: Path | None = None,
    ) -> None:
        self.client = client
        self.inventory = inventory
        self.config_cache_dir = config_cache_dir

    def read_config(self, family: str) -> bytes:
        config = self.inventory.config(family)
        if self.config_cache_dir is not None:
            path = self.config_cache_dir / f"{family}.json"
            if not path.is_file():
                raise ValueError(f"Task 349 cached config is absent: {path}")
            payload = path.read_bytes()
        else:
            response = self.client.get_object(
                Bucket=BUCKET,
                Key=config["key"],
                VersionId=config["version_id"],
            )
            body = response["Body"]
            try:
                payload = body.read()
            finally:
                body.close()
        if len(payload) != int(config["size"]):
            raise ValueError(f"short Task 349 {family} config read")
        if hashlib.sha256(payload).hexdigest() != config["sha256"]:
            raise ValueError(f"Task 349 {family} config SHA-256 differs")
        return payload

    def download_member(self, member: Member, destination: Path) -> str:
        start = member.offset_data
        remaining = member.size
        observed = 0
        digest = hashlib.sha256()
        with destination.open("xb") as output:
            while remaining:
                expected = min(8 * 1024 * 1024, remaining)
                range_start = start + observed
                range_end = range_start + expected - 1
                payload = None
                last_error: Exception | None = None
                for attempt in range(5):
                    body = None
                    try:
                        response = self.client.get_object(
                            Bucket=BUCKET,
                            Key=member.archive.key,
                            VersionId=member.archive.version_id,
                            Range=f"bytes={range_start}-{range_end}",
                        )
                        body = response["Body"]
                        candidate = body.read()
                        if len(candidate) != expected:
                            raise ValueError("short Task 349 tar-member range read")
                        payload = candidate
                        break
                    except Exception as error:
                        last_error = error
                        if attempt + 1 < 5:
                            time.sleep(2**attempt)
                    finally:
                        if body is not None:
                            body.close()
                if payload is None:
                    raise RuntimeError(
                        f"failed Task 349 member range {range_start}-{range_end}"
                    ) from last_error
                output.write(payload)
                digest.update(payload)
                observed += len(payload)
                remaining -= len(payload)
        if observed != member.size:
            raise ValueError("Task 349 member byte count differs")
        value = digest.hexdigest()
        if member.duplicate_sha256 is not None and value != member.duplicate_sha256:
            raise ValueError("Task 349 duplicate-member SHA-256 differs")
        return value


def make_s3_client(*, profile: str | None = None, region: str = REGION):
    import boto3

    session = boto3.Session(profile_name=profile, region_name=region)
    return session.client("s3", config=CLIENT_CONFIG)
