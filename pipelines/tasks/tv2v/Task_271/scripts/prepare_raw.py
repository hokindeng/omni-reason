#!/usr/bin/env python3
"""Read exact shared MOSEv2 S3 versions and extract train locally."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import boto3

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    META_TRAIN,
    SOURCE_REVISION,
    TRAIN_ARCHIVE_PARTS,
)
from src.pipeline.source import sha256_file  # noqa: E402


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path:
        raise ValueError(f"invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.lstrip("/")


def download_exact(
    descriptor: dict[str, Any], destination: Path, profile: str | None
) -> str:
    if destination.is_file():
        if destination.stat().st_size != int(descriptor["bytes"]):
            raise ValueError(f"cached byte mismatch: {destination}")
        if sha256_file(destination) != descriptor["sha256"]:
            raise ValueError(f"cached SHA-256 mismatch: {destination}")
        return "verified-existing"
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        raise ValueError(f"preserved partial download requires inspection: {partial}")
    bucket, key = parse_s3(str(descriptor["uri"]))
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    session.client("s3").download_file(
        bucket,
        key,
        str(partial),
        ExtraArgs={"VersionId": str(descriptor["version_id"])},
    )
    if partial.stat().st_size != int(descriptor["bytes"]):
        raise ValueError(f"downloaded byte mismatch: {destination}")
    if sha256_file(partial) != descriptor["sha256"]:
        raise ValueError(f"downloaded SHA-256 mismatch: {destination}")
    partial.replace(destination)
    return "downloaded"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    descriptors = (META_TRAIN, *TRAIN_ARCHIVE_PARTS)
    statuses: list[dict[str, Any]] = []
    for descriptor in descriptors:
        destination = args.cache_dir / str(descriptor["filename"])
        status = download_exact(descriptor, destination, args.aws_profile)
        statuses.append(
            {
                "filename": descriptor["filename"],
                "status": status,
                "bytes": descriptor["bytes"],
                "sha256": descriptor["sha256"],
                "version_id": descriptor["version_id"],
            }
        )

    marker = args.raw_root / ".TASK271_RAW_PREPARED.json"
    if marker.is_file():
        existing = json.loads(marker.read_text(encoding="utf-8"))
        if (
            existing.get("source_revision") != SOURCE_REVISION
            or not (args.raw_root / "meta_train.json").is_file()
            or not (args.raw_root / "train/JPEGImages").is_dir()
            or not (args.raw_root / "train/Annotations").is_dir()
        ):
            raise ValueError(f"invalid existing extraction marker: {marker}")
        extraction = "verified-existing"
    else:
        if args.raw_root.exists():
            raise ValueError(f"Raw root exists without a valid marker: {args.raw_root}")
        partial_root = args.raw_root.with_name(
            f".{args.raw_root.name}.partial-{os.getpid()}"
        )
        if partial_root.exists():
            raise ValueError(f"partial extraction requires inspection: {partial_root}")
        partial_root.mkdir(parents=True)
        process = subprocess.Popen(
            ["tar", "-xzf", "-", "-C", str(partial_root)], stdin=subprocess.PIPE
        )
        assert process.stdin is not None
        try:
            for descriptor in TRAIN_ARCHIVE_PARTS:
                path = args.cache_dir / str(descriptor["filename"])
                with path.open("rb") as handle:
                    shutil.copyfileobj(handle, process.stdin, length=8 * 1024 * 1024)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("MOSEv2 train extraction failed")
            shutil.copyfile(args.cache_dir / "meta_train.json", partial_root / "meta_train.json")
            marker_payload = {
                "schema": "task271-raw-preparation/1",
                "source_revision": SOURCE_REVISION,
                "shared_source": True,
                "objects": statuses,
            }
            (partial_root / marker.name).write_text(
                json.dumps(marker_payload, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            partial_root.rename(args.raw_root)
            extraction = "extracted"
        except Exception:
            if process.poll() is None:
                process.kill()
                process.wait()
            shutil.rmtree(partial_root, ignore_errors=True)
            raise

    report = {
        "schema": "task271-raw-preparation-report/1",
        "status": "PASS",
        "source_revision": SOURCE_REVISION,
        "downloads": statuses,
        "extraction": extraction,
        "raw_root": str(args.raw_root.resolve()),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
