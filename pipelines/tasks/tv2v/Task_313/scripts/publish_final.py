#!/usr/bin/env python3
"""Create-only Task 313 canonical Final publisher with exact-version readback."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT / "scripts"))
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from publish_validation import local_inventory, publish
from src import config


def parse_final_prefix(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    expected = f"final/taxonomy/{config.TASK_ID}_{config.TASK_NAME}/"
    if (
        parsed.scheme != "s3"
        or parsed.netloc != "__OMNI_TV2V_BUCKET__"
        or parsed.path.lstrip("/") != expected
    ):
        raise ValueError(
            "prefix differs from the exact canonical Task 313 Final prefix"
        )
    return parsed.netloc, expected


def load_full_inventory(path: Path) -> dict:
    record = json.loads(path.read_text(encoding="utf-8"))
    samples = record.get("samples")
    exclusions = record.get("exclusions")
    if (
        record.get("schema_version") != "tv2v-task313-full-inventory/1"
        or not isinstance(samples, list)
        or not isinstance(exclusions, list)
        or record.get("source_unit_count") != config.FULL_SOURCE_UNIT_COUNT
        or record.get("accepted_sample_count") != len(samples)
        or record.get("excluded_source_unit_count") != len(exclusions)
        or len(samples) + len(exclusions) != config.FULL_SOURCE_UNIT_COUNT
    ):
        raise ValueError("Full inventory census differs")
    return record


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--candidate-inventory", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--generation-commit", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if args.receipt.exists():
        raise FileExistsError(args.receipt)
    if not re.fullmatch(r"[0-9a-f]{40}", args.generation_commit):
        raise ValueError("generation commit must be full lowercase Git SHA")
    inventory = load_full_inventory(args.candidate_inventory)
    bucket, prefix = parse_final_prefix(args.prefix)
    records = local_inventory(
        args.source_root,
        args.generation_commit,
        expected_sample_count=inventory["accepted_sample_count"],
    )
    import boto3

    client = boto3.client("s3", region_name=args.region)
    verified, created, resumed = publish(
        client, records, bucket, prefix, apply=args.apply
    )
    receipt = {
        "schema_version": "tv2v-task313-final-readback/1",
        "s3_prefix": args.prefix,
        "generation_commit": args.generation_commit,
        "candidate_inventory_sha256": inventory["source_scan_sha256"],
        "source_unit_count": inventory["source_unit_count"],
        "sample_count": inventory["accepted_sample_count"],
        "excluded_source_unit_count": inventory["excluded_source_unit_count"],
        "verification": "complete-exact-versionid-readback",
        "mode": "create-only-apply" if args.apply else "verify-only-resume",
        "core_object_count": len(records),
        "payload_object_count": len(records),
        "payload_bytes": sum(record["bytes"] for record in records),
        "created_count": created,
        "resumed_count": resumed,
        "objects": verified,
        "verified_at_utc": datetime.now(timezone.utc)
        .isoformat()
        .replace("+00:00", "Z"),
        "pass": True,
    }
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(
        json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": "PASS",
                "created": created,
                "resumed": resumed,
                "objects": len(records),
                "samples": inventory["accepted_sample_count"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
