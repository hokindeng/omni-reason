#!/usr/bin/env python3
"""Materialize a frozen Task_477 Full source plan from public NOAA S3."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import boto3
from botocore import UNSIGNED
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source_plan import local_raw_path, validate_source_plan

MAX_DOWNLOAD_ATTEMPTS = 6
RETRYABLE_CLIENT_CODES = {
    "InternalError",
    "RequestTimeout",
    "ServiceUnavailable",
    "SlowDown",
}


def hash_file(path: Path) -> tuple[str, str]:
    sha256 = hashlib.sha256()
    md5 = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha256.update(chunk)
            md5.update(chunk)
    return sha256.hexdigest(), md5.hexdigest()


def retryable_download_error(error: Exception) -> bool:
    if isinstance(error, BotoCoreError):
        return True
    if not isinstance(error, ClientError):
        return False
    response = error.response
    status = int(response.get("ResponseMetadata", {}).get("HTTPStatusCode", 0))
    code = str(response.get("Error", {}).get("Code", ""))
    return status in {429, 500, 502, 503, 504} or code in RETRYABLE_CLIENT_CODES


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    if args.workers <= 0:
        parser.error("--workers must be positive")
    if args.output.exists():
        raise FileExistsError(
            f"refusing to overwrite materialization receipt: {args.output}"
        )
    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    validate_source_plan(plan)
    root = args.raw_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    client = boto3.client(
        "s3",
        config=Config(
            signature_version=UNSIGNED,
            max_pool_connections=max(10, args.workers),
            retries={"max_attempts": 10, "mode": "standard"},
        ),
    )

    def materialize(row: dict[str, object]) -> dict[str, object]:
        key = str(row["key"])
        destination = local_raw_path(root, key)
        if destination.exists():
            if not destination.is_file() or destination.stat().st_size != int(
                row["size"]
            ):
                raise ValueError(
                    f"existing Raw object does not match frozen size: {key}"
                )
            sha256, etag = hash_file(destination)
            if etag != row["etag"]:
                raise ValueError(f"existing Raw ETag/MD5 mismatch: {key}")
            return {
                **row,
                "sha256": sha256,
                "status": "verified-existing",
                "download_attempts": 0,
            }
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(
            f".{destination.name}.part-{os.getpid()}-{threading.get_ident()}"
        )
        if temporary.exists():
            raise FileExistsError(f"refusing to reuse partial download: {temporary}")
        for attempt in range(1, MAX_DOWNLOAD_ATTEMPTS + 1):
            try:
                response = client.get_object(
                    Bucket=plan["source"]["bucket"], Key=key
                )
                body = response["Body"]
                try:
                    if (
                        int(response["ContentLength"]) != int(row["size"])
                        or str(response["ETag"]).strip('"') != row["etag"]
                    ):
                        raise ValueError(
                            f"public object identity drift before download: {key}"
                        )
                    sha256 = hashlib.sha256()
                    md5 = hashlib.md5(usedforsecurity=False)
                    with temporary.open("xb") as handle:
                        while chunk := body.read(1024 * 1024):
                            handle.write(chunk)
                            sha256.update(chunk)
                            md5.update(chunk)
                finally:
                    body.close()
                if temporary.stat().st_size != int(row["size"]):
                    raise ValueError(f"downloaded Raw size mismatch: {key}")
                if md5.hexdigest() != row["etag"]:
                    raise ValueError(f"downloaded Raw ETag/MD5 mismatch: {key}")
                temporary.rename(destination)
                return {
                    **row,
                    "sha256": sha256.hexdigest(),
                    "status": "created",
                    "download_attempts": attempt,
                }
            except Exception as error:
                if temporary.exists():
                    temporary.unlink()
                if attempt == MAX_DOWNLOAD_ATTEMPTS or not retryable_download_error(
                    error
                ):
                    raise
                time.sleep(min(2 ** (attempt - 1), 8))
        raise AssertionError("unreachable download retry state")

    results = []
    created = verified = 0
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        for index, row in enumerate(
            executor.map(materialize, plan["objects"]), start=1
        ):
            results.append(row)
            created += row["status"] == "created"
            verified += row["status"] == "verified-existing"
            if index % 100 == 0:
                print(
                    json.dumps(
                        {
                            "processed": index,
                            "created": created,
                            "verified_existing": verified,
                        }
                    ),
                    flush=True,
                )
    identity = [
        {field: row[field] for field in ("key", "size", "etag", "sha256")}
        for row in results
    ]
    receipt = {
        "schema": "task477-full-raw-materialization/1",
        "result": "PASS",
        "plan_sha256": hashlib.sha256(args.plan.read_bytes()).hexdigest(),
        "object_count": len(results),
        "total_bytes": sum(int(row["size"]) for row in results),
        "created": created,
        "verified_existing": verified,
        "retried_downloads": sum(
            int(row["download_attempts"]) > 1 for row in results
        ),
        "max_download_attempts": max(
            (int(row["download_attempts"]) for row in results), default=0
        ),
        "materialized_inventory_sha256": hashlib.sha256(
            json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    if temporary.exists():
        raise FileExistsError(f"refusing to reuse temporary receipt: {temporary}")
    temporary.write_text(
        json.dumps(receipt, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    temporary.rename(args.output)
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
