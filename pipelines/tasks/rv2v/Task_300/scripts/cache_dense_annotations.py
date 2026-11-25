#!/usr/bin/env python3
"""Cache exact-version VISOR dense archives with bounded parallel retry."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pipeline.candidates import (
    SourceAsset,
    load_source_inventory,
    sha256_file,
)


def parse_s3_uri(uri: str) -> tuple[str, str]:
    match = re.fullmatch(r"s3://([^/]+)/(.+)", uri)
    if not match:
        raise ValueError(f"invalid S3 URI: {uri}")
    return match.group(1), match.group(2)


def obtain(
    video_id: str,
    asset: SourceAsset,
    cache: Path,
    profile: str | None,
    attempts: int,
) -> dict[str, Any]:
    destination = cache / f"{video_id}_interpolations.zip"
    if destination.exists() and destination.stat().st_size == asset.bytes:
        if asset.sha256 is not None and sha256_file(destination) == asset.sha256:
            return {"video_id": video_id, "status": "cached", "bytes": asset.bytes}
    bucket, key = parse_s3_uri(asset.uri)
    session = boto3.Session(profile_name=profile) if profile else boto3.Session()
    client = session.client(
        "s3",
        config=Config(retries={"max_attempts": 10, "mode": "adaptive"}),
    )
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        temporary = destination.with_name(f".{destination.name}.partial-{attempt}")
        temporary.unlink(missing_ok=True)
        try:
            with temporary.open("wb") as stream:
                client.download_fileobj(
                    Bucket=bucket,
                    Key=key,
                    Fileobj=stream,
                    ExtraArgs={"VersionId": asset.version_id},
                )
            if temporary.stat().st_size != asset.bytes:
                raise ValueError("downloaded dense archive size mismatch")
            if asset.sha256 is None or sha256_file(temporary) != asset.sha256:
                raise ValueError("downloaded dense archive SHA-256 mismatch")
            destination.unlink(missing_ok=True)
            temporary.rename(destination)
            return {"video_id": video_id, "status": "downloaded", "bytes": asset.bytes}
        except Exception as error:
            last_error = error
            temporary.unlink(missing_ok=True)
            time.sleep(2 * attempt)
    raise RuntimeError(f"failed dense annotation {video_id}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--attempts", type=int, default=3)
    arguments = parser.parse_args()
    if not 1 <= arguments.concurrency <= 8:
        raise ValueError("concurrency must be in [1, 8]")
    if not 1 <= arguments.attempts <= 10:
        raise ValueError("attempts must be in [1, 10]")
    records = load_source_inventory(arguments.source_inventory)
    arguments.cache.mkdir(parents=True, exist_ok=True)
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=arguments.concurrency) as executor:
        futures = {
            executor.submit(
                obtain,
                record.video_id,
                record.dense_annotations,
                arguments.cache,
                arguments.aws_profile,
                arguments.attempts,
            ): record.video_id
            for record in records
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(f"[{len(results)}/156] {result['video_id']} {result['status']}", flush=True)
    results.sort(key=lambda item: item["video_id"])
    print(
        json.dumps(
            {
                "files": len(results),
                "bytes": sum(int(item["bytes"]) for item in results),
                "downloaded": sum(item["status"] == "downloaded" for item in results),
                "cached": sum(item["status"] == "cached" for item in results),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
