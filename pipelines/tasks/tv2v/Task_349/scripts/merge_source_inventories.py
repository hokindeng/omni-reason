#!/usr/bin/env python3
"""Merge four verified Task 349 family inventories deterministically."""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    BUCKET,
    EXPECTED_RAW_BYTES,
    EXPECTED_RAW_OBJECTS,
    FAMILIES,
    RAW_PREFIX,
    SOURCE_REVISION,
)
from src.pipeline.inventory import canonical_digest, load_inventory  # noqa: E402


def _load(path: Path, expected_family: str) -> dict[str, object]:
    value = json.loads(gzip.decompress(path.read_bytes()))
    if value.get("schema_version") != "task349-reco-family-inventory/1":
        raise ValueError(f"unsupported family inventory: {path}")
    unsigned = dict(value)
    observed = unsigned.pop("inventory_digest", None)
    if observed != canonical_digest(unsigned):
        raise ValueError(f"family inventory digest differs: {path}")
    if (
        value.get("family") != expected_family
        or value.get("source_revision") != SOURCE_REVISION
        or value.get("bucket") != BUCKET
        or value.get("raw_prefix") != RAW_PREFIX
    ):
        raise ValueError(f"family inventory source identity differs: {path}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for family in FAMILIES:
        parser.add_argument(f"--{family.name}", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    configs = {}
    archives = []
    source_members = []
    target_members = []
    family_summaries = {}
    for family in FAMILIES:
        value = _load(getattr(args, family.name), family.name)
        summary = value["summary"]
        if (
            summary["raw_object_count"] != EXPECTED_RAW_OBJECTS
            or summary["raw_bytes"] != EXPECTED_RAW_BYTES
            or summary["source_archive_count"] != family.source_archives
            or summary["target_archive_count"] != family.target_archives
            or summary["eligible_samples"] != family.eligible_samples
            or summary["eligible_unique_pairs"] != family.eligible_unique_pairs
            or summary["eligible_source_groups"] != family.eligible_source_groups
            or summary["excluded_rows"] != family.excluded_rows
            or summary["excluded_indices_sha256"] != family.excluded_indices_sha256
        ):
            raise ValueError(f"{family.name} inventory summary differs")
        offset = len(archives)
        configs[family.name] = value["config"]
        archives.extend(value["archives"])
        source_members.extend(
            [family.name, row[0], int(row[1]) + offset, *row[2:]]
            for row in value["source_members"]
        )
        target_members.extend(
            [family.name, row[0], int(row[1]) + offset, *row[2:]]
            for row in value["target_members"]
        )
        family_summaries[family.name] = summary

    payload = {
        "schema_version": "task349-reco-source-inventory/1",
        "dataset": "HiDream-ai/ReCo-Data",
        "source_revision": SOURCE_REVISION,
        "bucket": BUCKET,
        "raw_prefix": RAW_PREFIX,
        "configs": configs,
        "archives": archives,
        "source_members": source_members,
        "target_members": target_members,
        "summary": {
            "raw_object_count": EXPECTED_RAW_OBJECTS,
            "raw_bytes": EXPECTED_RAW_BYTES,
            "archive_count": len(archives),
            "family_order": [family.name for family in FAMILIES],
            "families": family_summaries,
        },
    }
    payload["inventory_digest"] = canonical_digest(payload)
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    compressed = gzip.compress(encoded, compresslevel=9, mtime=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as output:
        output.write(compressed)
    loaded = load_inventory(args.output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "compressed_bytes": len(compressed),
                "inventory_digest": loaded.digest,
                "archive_count": len(loaded.archives),
                "source_member_locations": len(source_members),
                "target_member_locations": len(target_members),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

