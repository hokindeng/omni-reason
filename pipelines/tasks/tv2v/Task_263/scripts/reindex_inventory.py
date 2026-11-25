#!/usr/bin/env python3
"""Reindex one sealed v1.1 Task 263 census without rescanning Raw."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import (
    LEGACY_V1_1_1_INVENTORY_IDENTITY,
    MANIFEST_URI,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import Task263Pipeline


def digest(payload: dict) -> str:
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = json.loads(args.input.read_text(encoding="utf-8"))
    if source.get("schema_version") != "task263-eligibility-inventory/1":
        parser.error("input must be a sealed task263-eligibility-inventory/1 census")
    frozen = dict(source)
    observed_digest = frozen.pop("inventory_digest", None)
    if observed_digest != digest(frozen):
        parser.error("input inventory digest is invalid")
    if observed_digest != LEGACY_V1_1_1_INVENTORY_IDENTITY.source_inventory_digest:
        parser.error("input is not the approved official v1.1.0 census")
    if source.get("task") != {"id": TASK_ID, "name": TASK_NAME}:
        parser.error("input task identity differs")
    if source.get("source_manifest_uri") != MANIFEST_URI:
        parser.error("input source manifest differs")
    if source.get("source_capture_count") != LEGACY_V1_1_1_INVENTORY_IDENTITY.source_capture_count:
        parser.error("input source capture count differs")
    old_policy = dict(source.get("policy") or {})
    if old_policy.pop("pipeline_version", None) != "1.1.0":
        parser.error("input inventory is not the approved v1.1.0 census")
    expected_policy = Task263Pipeline._inventory_policy()
    old_policy["eligibility_policy_version"] = "1.1.0"
    if old_policy != expected_policy:
        parser.error("input eligibility policy differs beyond pipeline version")
    entries = source.get("eligible_candidates")
    if not isinstance(entries, list) or source.get("counts", {}).get(
        "eligible_candidates"
    ) != len(entries):
        parser.error("input eligible candidate count differs")
    if len(entries) != LEGACY_V1_1_1_INVENTORY_IDENTITY.eligible_candidate_count:
        parser.error("input is not the complete approved candidate set")
    output_entries = []
    selectors = set()
    for dataset_index, original in enumerate(entries):
        item = dict(original)
        source_coordinate_id = item.pop("sample_id", None)
        selector = (item.get("video_id"), item.get("segment_index"), item.get("uid"))
        if source_coordinate_id is None or selector in selectors:
            parser.error("input candidate identity is missing or duplicated")
        selectors.add(selector)
        item["source_coordinate_id"] = source_coordinate_id
        item["dataset_index"] = dataset_index
        item["sample_id"] = f"{TASK_ID}_{TASK_NAME}_{dataset_index:09d}"
        output_entries.append(item)
    payload = {
        "schema_version": "task263-eligibility-inventory/2",
        "task": source["task"],
        "source_manifest_uri": source["source_manifest_uri"],
        "source_capture_count": source["source_capture_count"],
        "policy": expected_policy,
        "policy_digest": digest(expected_policy),
        "source_inventory_digest": observed_digest,
        "shard_digests": source["shard_digests"],
        "counts": source["counts"],
        "eligible_candidates": output_entries,
    }
    payload["inventory_digest"] = digest(payload)
    if payload["inventory_digest"] != LEGACY_V1_1_1_INVENTORY_IDENTITY.continuous_inventory_digest:
        parser.error("reindexed inventory differs from the frozen official continuous census")
    Task263Pipeline._write_json_once(args.output, payload)
    print(
        json.dumps(
            {
                "input_inventory_digest": observed_digest,
                "inventory_digest": payload["inventory_digest"],
                "sample_count": len(output_entries),
                "first_sample_id": output_entries[0]["sample_id"],
                "last_sample_id": output_entries[-1]["sample_id"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
