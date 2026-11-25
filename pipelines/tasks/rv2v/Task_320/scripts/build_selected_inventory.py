#!/usr/bin/env python3
"""Bind the exact sealed 10,000-sample Raw population without video download."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path, PurePosixPath
import sys
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT / "src"))

from pipeline.config import (  # noqa: E402
    POPULATION_KEY,
    POPULATION_SHA256,
    POPULATION_VERSION_ID,
)
from pipeline.selection import (  # noqa: E402
    SelectionContractError,
    build_selected_inventory,
    sha256_bytes,
    validate_population_manifest,
)


def read_exact_json(
    client: Any,
    *,
    bucket: str,
    key: str,
    version_id: str,
    expected_bytes: int | None,
    expected_sha256: str,
) -> dict[str, Any]:
    response = client.get_object(
        Bucket=bucket,
        Key=key,
        VersionId=version_id,
        ChecksumMode="ENABLED",
    )
    body = response["Body"].read()
    if expected_bytes is not None and len(body) != expected_bytes:
        raise SelectionContractError(f"exact object byte count differs: {key}")
    if sha256_bytes(body) != expected_sha256:
        raise SelectionContractError(f"exact object SHA-256 differs: {key}")
    expected_checksum = base64.b64encode(bytes.fromhex(expected_sha256)).decode("ascii")
    if response.get("ChecksumSHA256") != expected_checksum:
        raise SelectionContractError(f"exact object S3 checksum differs: {key}")
    return json.loads(body)


def metadata_upload(row: dict[str, Any]) -> dict[str, Any]:
    matches = [
        item
        for item in row["uploads"]
        if PurePosixPath(item["key"]).name == "metadata.json"
    ]
    if len(matches) != 1:
        raise SelectionContractError(
            f"selected sample lacks one metadata.json: {row.get('sample_id')}"
        )
    return matches[0]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bucket", default="__OMNI_TV2V_BUCKET__")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite inventory: {args.output}")
    if not 1 <= args.workers <= 64:
        raise ValueError("workers must be in [1, 64]")
    import boto3

    client = boto3.client("s3", region_name=args.region)
    population = read_exact_json(
        client,
        bucket=args.bucket,
        key=POPULATION_KEY,
        version_id=POPULATION_VERSION_ID,
        expected_bytes=20_454_079,
        expected_sha256=POPULATION_SHA256,
    )
    validate_population_manifest(population)
    metadata_by_id: dict[str, Any] = {}

    def download(row: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        upload = metadata_upload(row)
        return row["sample_id"], read_exact_json(
            client,
            bucket=args.bucket,
            key=upload["key"],
            version_id=upload["version_id"],
            expected_bytes=upload["bytes"],
            expected_sha256=upload["sha256"],
        )

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(download, row) for row in population["samples"]}
        for future in as_completed(futures):
            raw_sample_id, metadata = future.result()
            metadata_by_id[raw_sample_id] = metadata
    inventory = build_selected_inventory(population, metadata_by_id)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(inventory, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(
        json.dumps(
            {
                "status": "COMPLETE",
                "sample_count": inventory["sample_count"],
                "raw_object_count": inventory["raw_object_count"],
                "inventory_sha256": inventory["inventory_sha256"],
                "video_payload_downloaded": False,
                "output": str(args.output),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
