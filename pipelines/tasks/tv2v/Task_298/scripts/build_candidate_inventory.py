#!/usr/bin/env python3
"""Resolve and seal the exact Full candidate inventory for Task 298."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import REGION, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.inventory import SCHEMA_VERSION, seal_inventory  # noqa: E402
from src.pipeline.source import (  # noqa: E402
    download_cached,
    load_manifest,
    resolve_candidate,
)


def load_ordinals(path: Path) -> list[int]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        values = payload
    elif isinstance(payload, dict) and isinstance(payload.get("samples"), list):
        values = [item["ordinal"] for item in payload["samples"]]
    elif isinstance(payload, dict) and isinstance(
        payload.get("retained_record_bindings"), list
    ):
        values = [item["ordinal"] for item in payload["retained_record_bindings"]]
    else:
        raise ValueError("ordinal_manifest_invalid")
    ordinals = [int(value) for value in values]
    if not ordinals or len(ordinals) != len(set(ordinals)) or any(value < 0 for value in ordinals):
        raise ValueError("ordinal_manifest_invalid")
    return ordinals


def unique_cache_objects(records: list[dict]) -> list[tuple[str, str]]:
    """Return each exact Raw payload once, preserving first-seen order."""
    objects: list[tuple[str, str]] = []
    versions_by_key: dict[str, str] = {}
    for record in records:
        for key_field, role in (
            ("trajectory_key", "trajectory"),
            ("video_key", "video"),
        ):
            key = record[key_field]
            version_id = record["raw_objects"][role]["version_id"]
            previous = versions_by_key.get(key)
            if previous is not None and previous != version_id:
                raise ValueError(f"conflicting_raw_versions:{key}")
            if previous is None:
                versions_by_key[key] = version_id
                objects.append((key, version_id))
    return objects


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ordinals-json", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite candidate inventory: {args.output}")
    if args.workers < 1 or args.workers > 16:
        raise ValueError("workers_must_be_between_1_and_16")
    ordinals = load_ordinals(args.ordinals_json)
    s3 = boto3.client(
        "s3",
        region_name=REGION,
        config=Config(
            max_pool_connections=max(16, args.workers * 2),
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    manifest = load_manifest(s3)

    def resolve(ordinal: int):
        candidate = resolve_candidate(s3, manifest, ordinal)
        record = asdict(candidate)
        record["raw_objects"] = {
            role: identity
            for role, identity in record["raw_objects"].items()
            if role != "manifest"
        }
        return record

    resolved = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {executor.submit(resolve, ordinal): ordinal for ordinal in ordinals}
        for completed, future in enumerate(as_completed(futures), 1):
            ordinal = futures[future]
            resolved[ordinal] = future.result()
            if completed % 100 == 0 or completed == len(ordinals):
                print(
                    json.dumps({"resolved": completed, "total": len(ordinals)}),
                    file=sys.stderr,
                    flush=True,
                )
    ordered_records = [resolved[ordinal] for ordinal in ordinals]
    if args.cache_root is not None:
        cache_objects = unique_cache_objects(ordered_records)
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            futures = {
                executor.submit(download_cached, s3, key, version_id, args.cache_root): key
                for key, version_id in cache_objects
            }
            for completed, future in enumerate(as_completed(futures), 1):
                future.result()
                if completed % 100 == 0 or completed == len(cache_objects):
                    print(
                        json.dumps(
                            {"cached_objects": completed, "cache_total": len(cache_objects)}
                        ),
                        file=sys.stderr,
                        flush=True,
                    )
    value = seal_inventory(
        {
            "schema_version": SCHEMA_VERSION,
            "task": {"id": TASK_ID, "name": TASK_NAME},
            "raw_manifest": manifest["_object_identity"],
            "record_count": len(ordinals),
            "records": ordered_records,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "status": "SEALED",
                "record_count": len(ordinals),
                "inventory_digest": value["inventory_digest"],
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
