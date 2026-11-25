"""Standard Task 673 entry point."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core.base import resolve_clean_commit  # noqa: E402
from src.pipeline.pipeline import generate_one, sample_id  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--num-samples", type=int)
    selection.add_argument("--sample-ids", type=str)
    args = parser.parse_args()
    commit = resolve_clean_commit(REPO_ROOT)
    inventory = json.loads((TASK_ROOT / "source_inventory.json").read_text(encoding="utf-8"))
    if inventory["schema_version"] != "task673-droid-source-inventory/1" or inventory["record_count"] != 549:
        raise ValueError("invalid frozen source inventory")
    records = inventory["records"]
    if args.num_samples is not None:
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
