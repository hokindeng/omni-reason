#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import RAW_S3_PREFIX  # noqa: E402


def _write_same_or_fail(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if not path.is_file() or path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different report: {path}")
        return
    temporary = path.with_name(f".{path.name}.tmp")
    if temporary.exists():
        raise FileExistsError(f"Temporary report collision: {temporary}")
    temporary.write_bytes(payload)
    temporary.rename(path)


def _parse_s3_uri(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    bucket, separator, prefix = uri[5:].partition("/")
    if not separator or not bucket or not prefix.strip("/"):
        raise ValueError(f"S3 URI must include bucket and prefix: {uri}")
    return bucket, prefix.strip("/")


def _verify_one(client: Any, *, bucket: str, record: dict[str, Any]) -> None:
    version_id = record.get("version_id")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"Missing VersionId for {record.get('s3_key')}")
    response = client.get_object(
        Bucket=bucket,
        Key=record["s3_key"],
        VersionId=version_id,
    )
    if response.get("VersionId") != version_id:
        raise ValueError(f"S3 returned a different VersionId for {record['s3_key']}")
    if int(response["ContentLength"]) != record["bytes"]:
        raise ValueError(f"S3 ContentLength differs for {record['s3_key']}")
    digest = hashlib.sha256()
    observed_bytes = 0
    body = response["Body"]
    while chunk := body.read(8 * 1024 * 1024):
        digest.update(chunk)
        observed_bytes += len(chunk)
    if observed_bytes != record["bytes"]:
        raise ValueError(
            f"S3 readback byte count differs for {record['s3_key']}: "
            f"{observed_bytes} != {record['bytes']}"
        )
    if digest.hexdigest() != record["sha256"]:
        raise ValueError(f"S3 readback SHA-256 differs for {record['s3_key']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full exact-VersionId SHA-256 readback of Task 156 Raw S3"
    )
    parser.add_argument("--staging-report", type=Path, required=True)
    parser.add_argument("--aws-profile")
    parser.add_argument("--workers", type=int, default=64)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    staging = json.loads(args.staging_report.read_bytes())
    if (
        staging.get("schema_version") != "task-156-raw-source-inventory/1"
        or staging.get("result") != "PASS"
        or not isinstance(staging.get("objects"), list)
    ):
        raise ValueError("Staging report is not a completed Task 156 Raw inventory")
    destination = staging.get("destination")
    if not isinstance(destination, str) or destination.rstrip("/") != RAW_S3_PREFIX:
        raise ValueError(
            "Staging report destination is not the frozen Task 156 Raw prefix"
        )
    bucket, prefix = _parse_s3_uri(staging["destination"])
    payload_records = staging["objects"]
    if any(not isinstance(record, dict) for record in payload_records):
        raise ValueError("Staging report contains a non-object payload record")
    if staging.get("payload_object_count") != len(payload_records) or staging.get(
        "payload_bytes"
    ) != sum(record.get("bytes", -1) for record in payload_records):
        raise ValueError(
            "Staging report payload totals do not match its object records"
        )
    inventory_object = staging.get("inventory_object")
    if not isinstance(inventory_object, dict):
        raise ValueError("Staging report lacks its content-addressed inventory object")
    records = [*payload_records, inventory_object]
    if any(
        not isinstance(record, dict)
        or not str(record.get("s3_key", "")).startswith(prefix + "/")
        for record in records
    ):
        raise ValueError("Staging report contains an object outside its destination")
    session = (
        boto3.Session(profile_name=args.aws_profile)
        if args.aws_profile
        else boto3.Session()
    )
    client = session.client(
        "s3",
        config=BotoConfig(
            max_pool_connections=args.workers,
            retries={"max_attempts": 8, "mode": "adaptive"},
        ),
    )
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(_verify_one, client, bucket=bucket, record=record): record
            for record in records
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            future.result()
            if completed % 1_000 == 0 or completed == len(futures):
                print(
                    f"readback_verified={completed}/{len(futures)}",
                    file=sys.stderr,
                    flush=True,
                )
    identity = [
        {
            "s3_key": record["s3_key"],
            "version_id": record["version_id"],
            "bytes": record["bytes"],
            "sha256": record["sha256"],
        }
        for record in records
    ]
    identity_digest = hashlib.sha256(
        json.dumps(
            identity,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    report = {
        "schema_version": "task-156-raw-s3-readback/1",
        "destination": staging["destination"],
        "payload_object_count": len(payload_records),
        "payload_bytes": sum(record["bytes"] for record in payload_records),
        "auxiliary_object_count": 1,
        "total_object_count": len(records),
        "total_bytes": sum(record["bytes"] for record in records),
        "versioned_identity_sha256": identity_digest,
        "verification": "full-object exact-VersionId SHA-256 readback",
        "result": "PASS",
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8") + b"\n"
    _write_same_or_fail(args.report.resolve(), payload)
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ClientError, FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
