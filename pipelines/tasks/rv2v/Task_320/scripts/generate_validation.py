#!/usr/bin/env python3
"""Create-only generate Task320's eight formal RV2V Validation units."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT / "src"))
sys.path.insert(0, str(REPOSITORY_ROOT))

from pipeline.config import TASK_ID, TASK_NAME  # noqa: E402
from pipeline.validation import (  # noqa: E402
    build_sample,
    canonical_json,
    load_selection,
    parse_s3_uri,
    publish_sample,
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def assert_clean_commit(commit: str) -> None:
    observed = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "status", "--porcelain"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if observed != commit or dirty:
        raise RuntimeError("formal generation requires the exact clean producing commit")


def list_current_keys(client: object, bucket: str, prefix: str) -> set[str]:
    result: set[str] = set()
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        result.update(str(item["Key"]) for item in page.get("Contents", []))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--destination-prefix", required=True)
    parser.add_argument("--generation-run-id", required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--receipt-output", type=Path, required=True)
    parser.add_argument("--ffprobe", default="ffprobe")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.receipt_output.exists():
        raise FileExistsError(args.receipt_output)
    if len(args.pipeline_commit) != 40 or len(args.generation_run_id) != 64:
        raise ValueError("commit or generation run ID has an invalid length")
    expected = (
        f"s3://__OMNI_RV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs/"
        f"{args.generation_run_id}/gate-b/"
    )
    if args.destination_prefix != expected:
        raise ValueError("Validation destination is not derived from the generation run ID")
    assert_clean_commit(args.pipeline_commit)
    selection = load_selection(args.selection_manifest)
    client = boto3.client(
        "s3",
        region_name=args.region,
        config=Config(
            max_pool_connections=32,
            connect_timeout=10,
            read_timeout=120,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    bucket, prefix = parse_s3_uri(args.destination_prefix)
    allowed_roots = {f"{prefix}/{item['sample_id']}/" for item in selection["samples"]}
    unexpected = sorted(
        key
        for key in list_current_keys(client, bucket, prefix)
        if not any(key.startswith(root) for root in allowed_roots)
    )
    if unexpected:
        raise RuntimeError(f"Validation prefix contains unexpected keys: {unexpected[:5]}")
    started = utc_now()
    records = []
    with tempfile.TemporaryDirectory(prefix="task320-gate-b-", dir="/opt/task320") as temporary:
        work_root = Path(temporary)
        for selected in selection["samples"]:
            sample_root = work_root / selected["sample_id"]
            build_sample(
                client,
                selected=selected,
                reference_root=args.reference_root,
                sample_root=sample_root,
                pipeline_commit=args.pipeline_commit,
                ffprobe=args.ffprobe,
            )
            records.append(
                publish_sample(
                    client,
                    sample_root=sample_root,
                    destination_prefix=args.destination_prefix,
                    pipeline_commit=args.pipeline_commit,
                )
            )
            shutil.rmtree(sample_root)
    receipt = {
        "schema_version": "task320-gate-b-generation-receipt/1",
        "task": TASK_ID,
        "generation_run_id": args.generation_run_id,
        "pipeline_commit": args.pipeline_commit,
        "selection_sha256": selection["selection_sha256"],
        "destination_prefix": args.destination_prefix,
        "started_at_utc": started,
        "completed_at_utc": utc_now(),
        "sample_count": len(records),
        "created_object_count": sum(item["created_object_count"] for item in records),
        "verified_object_count": sum(item["verified_object_count"] for item in records),
        "payload_bytes": sum(item["payload_bytes"] for item in records),
        "metadata_last": True,
        "create_only": True,
        "samples": records,
    }
    args.receipt_output.parent.mkdir(parents=True, exist_ok=True)
    args.receipt_output.write_bytes(canonical_json(receipt) + b"\n")
    print(
        json.dumps(
            {
                "status": "VERIFIED",
                "sample_count": receipt["sample_count"],
                "created_object_count": receipt["created_object_count"],
                "verified_object_count": receipt["verified_object_count"],
                "payload_bytes": receipt["payload_bytes"],
                "receipt": str(args.receipt_output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
