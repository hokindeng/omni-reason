#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline import SOURCE_MIRROR_PREFIX, load_source_inventory
from src.pipeline.s3_store import S3Store
from src.pipeline.source import validate_source_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mirror audited Task 134 sources into its versioned Validation namespace"
    )
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--s3-prefix", default=SOURCE_MIRROR_PREFIX)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-1")
    parser.add_argument("--audit-output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.s3_prefix != SOURCE_MIRROR_PREFIX:
        raise SystemExit(f"s3-prefix must equal {SOURCE_MIRROR_PREFIX}")
    inventory = load_source_inventory(args.source_inventory)
    store = S3Store(profile=args.profile, region=args.region)
    records = []
    for candidate in inventory.candidates:
        source = validate_source_file(candidate, args.raw_root)
        record = store.put_file_no_overwrite(
            source,
            f"{SOURCE_MIRROR_PREFIX}{candidate.source_id}",
        )
        records.append(record)
        print(f"{record.action} {candidate.source_id}", flush=True)
    inventory_record = store.put_file_no_overwrite(
        args.source_inventory,
        f"{SOURCE_MIRROR_PREFIX}_SOURCE_INVENTORY.json",
    )
    audit = {
        "schema_version": "task134-source-mirror-audit/1",
        "source_inventory_sha256": inventory.file_sha256,
        "s3_prefix": SOURCE_MIRROR_PREFIX,
        "source_object_count": len(records),
        "source_bytes": sum(record.bytes for record in records),
        "uploaded": sum(record.action == "uploaded" for record in records),
        "verified_existing": sum(
            record.action == "skipped-valid-existing" for record in records
        ),
        "objects": [asdict(record) for record in records],
        "inventory_object": asdict(inventory_record),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    args.audit_output.parent.mkdir(parents=True, exist_ok=True)
    args.audit_output.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "source_object_count": audit["source_object_count"],
                "source_bytes": audit["source_bytes"],
                "uploaded": audit["uploaded"],
                "verified_existing": audit["verified_existing"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
