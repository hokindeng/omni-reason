#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tarfile
import zipfile
from pathlib import Path, PurePosixPath

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    RAW_S3_PREFIX,
    REPAIRED_SEQUENCE_ID,
    REPAIR_ARCHIVE_BYTES,
    REPAIR_ARCHIVE_KEY,
    REPAIR_ARCHIVE_SHA256,
    SOURCE_ARCHIVE_BYTES,
    SOURCE_ARCHIVE_KEY,
    SOURCE_ARCHIVE_SHA256,
)


def parse_s3(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Not an S3 URI: {uri}")
    bucket, separator, prefix = uri[5:].partition("/")
    if not separator or not bucket or not prefix:
        raise ValueError(f"S3 URI requires bucket and prefix: {uri}")
    return bucket, prefix.rstrip("/")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify(path: Path, *, expected_size: int, expected_sha256: str) -> None:
    if path.stat().st_size != expected_size:
        raise ValueError(f"Unexpected size for {path}: {path.stat().st_size}")
    observed = sha256(path)
    if observed != expected_sha256:
        raise ValueError(f"Unexpected SHA-256 for {path}: {observed}")


def safe_member(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts


def main() -> int:
    parser = argparse.ArgumentParser(description="Stage and verify Task 115 VSPW Raw")
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--raw-s3-prefix", default=RAW_S3_PREFIX)
    parser.add_argument("--aws-profile")
    args = parser.parse_args()
    destination = args.destination.resolve()
    marker = destination / "STAGE_COMPLETE.json"
    if marker.is_file():
        print(marker.read_text(encoding="utf-8"), end="")
        return 0
    destination.mkdir(parents=True, exist_ok=True)
    downloads = destination / ".downloads"
    downloads.mkdir(exist_ok=True)
    bucket, prefix = parse_s3(args.raw_s3_prefix)
    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    s3 = session.client("s3")
    archive = downloads / Path(SOURCE_ARCHIVE_KEY).name
    repair = downloads / Path(REPAIR_ARCHIVE_KEY).name
    for path, key, size, digest in (
        (archive, SOURCE_ARCHIVE_KEY, SOURCE_ARCHIVE_BYTES, SOURCE_ARCHIVE_SHA256),
        (repair, REPAIR_ARCHIVE_KEY, REPAIR_ARCHIVE_BYTES, REPAIR_ARCHIVE_SHA256),
    ):
        if not path.exists():
            s3.download_file(bucket, f"{prefix}/{key}", str(path))
        verify(path, expected_size=size, expected_sha256=digest)
    extracted = destination / "VSPW_480p"
    if extracted.exists():
        raise FileExistsError(
            f"Refusing ambiguous partial extraction without {marker}: {extracted}"
        )
    with zipfile.ZipFile(archive) as source:
        bad_path = next((item.filename for item in source.infolist() if not safe_member(item.filename)), None)
        if bad_path is not None:
            raise ValueError(f"Unsafe ZIP member: {bad_path}")
        bad_crc = source.testzip()
        if bad_crc is not None:
            raise ValueError(f"ZIP CRC failure: {bad_crc}")
        source.extractall(destination)
    with tarfile.open(repair) as source:
        members = source.getmembers()
        bad_member = next(
            (
                member.name
                for member in members
                if not safe_member(member.name)
                or not (member.isfile() or member.isdir())
            ),
            None,
        )
        if bad_member is not None:
            raise ValueError(f"Unsafe repair TAR member: {bad_member}")
        source.extractall(extracted / "data", members=members)
    repaired_origin = extracted / "data" / REPAIRED_SEQUENCE_ID / "origin"
    zero_byte = [
        path.name
        for path in repaired_origin.glob("*.jpg")
        if path.stat().st_size == 0
    ]
    if zero_byte:
        raise ValueError(f"Official repair left zero-byte JPEGs: {zero_byte}")
    payload = {
        "schema": "task115-vspw-stage/1",
        "raw_s3_prefix": args.raw_s3_prefix.rstrip("/"),
        "source_archive_sha256": SOURCE_ARCHIVE_SHA256,
        "repair_archive_sha256": REPAIR_ARCHIVE_SHA256,
        "repair_sequence": REPAIRED_SEQUENCE_ID,
        "valid": True,
    }
    marker.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    print(marker.read_text(encoding="utf-8"), end="")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, ValueError, zipfile.BadZipFile) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
