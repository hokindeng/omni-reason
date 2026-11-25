"""Standard Task 674 entry point."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import full_eligible_records, generate_one, sample_id  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--inventory-path", type=Path, help="exact external Full inventory; default is the Gate B candidate inventory")
    parser.add_argument("--inventory-sha256", help="required SHA-256 when --inventory-path is supplied")
    parser.add_argument("--exclusions-path", type=Path, help="exact external Full quality exclusions")
    parser.add_argument("--exclusions-sha256", help="required SHA-256 when --exclusions-path is supplied")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-ids", type=str)
    selection.add_argument("--full", action="store_true", help="all candidates in the externally frozen Full inventory except exact exclusions")
    args = parser.parse_args()
    for path in (args.output_root, args.cache_root):
        if path.resolve().is_relative_to(REPO_ROOT.resolve()):
            raise ValueError("output and cache must be outside the repository")
    commit = resolve_clean_commit(REPO_ROOT)
    inventory_path = args.inventory_path or TASK_ROOT / "source_inventory.json"
    if args.inventory_path:
        if not args.inventory_sha256 or hashlib.sha256(inventory_path.read_bytes()).hexdigest() != args.inventory_sha256:
            raise ValueError("external inventory SHA-256 mismatch")
    elif args.inventory_sha256:
        raise ValueError("inventory SHA-256 requires an external inventory path")
    inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
    if inventory["schema_version"] != "task674-robot-source-inventory/1" or inventory["record_count"] != len(inventory["records"]):
        raise ValueError("invalid frozen source inventory")
    records = inventory["records"]
    if args.full:
        if not args.inventory_path or not args.exclusions_path or not args.exclusions_sha256:
            raise ValueError("Full requires an exact external inventory and exclusions")
        if hashlib.sha256(args.exclusions_path.read_bytes()).hexdigest() != args.exclusions_sha256:
            raise ValueError("external exclusions SHA-256 mismatch")
        if json.loads(args.exclusions_path.read_text(encoding="utf-8"))["schema_version"] != "task674-full-exclusions/1":
            raise ValueError("Full requires Full exclusions, not Gate B candidate exclusions")
        records = full_eligible_records(inventory, args.exclusions_path, inventory_path)
    elif args.exclusions_path or args.exclusions_sha256:
        raise ValueError("exclusions are only valid with --full")
    elif args.num_samples is not None:
        if args.num_samples <= 0 or args.num_samples > len(records):
            raise ValueError("num-samples outside frozen inventory")
        records = records[: args.num_samples]
    elif args.sample_ids:
        ids = args.sample_ids.split(",")
        requested = set(ids)
        if len(ids) != len(requested):
            raise ValueError("sample-ids contain duplicates")
        records = [record for record in records if sample_id(record) in requested]
        if len(records) != len(requested):
            raise ValueError("sample-ids include unknown IDs")
    args.output_root.mkdir(parents=True, exist_ok=True)
    import boto3

    s3 = boto3.client("s3", region_name="us-east-2")
    counts = {"created": 0, "skipped": 0}
    for record in records:
        counts[generate_one(s3, record, args.output_root, args.cache_root, commit)] += 1
    print(json.dumps({"commit": commit, "selected": len(records), **counts}, sort_keys=True))


if __name__ == "__main__":
    main()
