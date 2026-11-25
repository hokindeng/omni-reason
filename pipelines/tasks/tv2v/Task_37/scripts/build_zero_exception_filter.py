#!/usr/bin/env python3
"""Freeze every historical no-visible-plant Input as an effective-cohort exclusion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def canonical(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    rows = []
    for source in inventory["sources"]:
        if source.get("input_visibility_lane") != "pre_emergence_to_germination":
            continue
        rows.append({
            "historical_index": source["index"],
            "source_id": source["source_id"],
            "release_id": source["release_id"],
            "sequence_id": source["sequence_id"],
            "input_visibility_lane": source["input_visibility_lane"],
            "target_stage": source["target_stage"],
            "reason": "Input contains no human-visible sprout, root, crown, or seedling",
        })
    if len(rows) != 70:
        raise ValueError(f"expected 70 historical exceptions, found {len(rows)}")
    payload = {
        "schema_version": "task37-zero-exception-visible-input-filter/1.0.0",
        "status": "PASS",
        "policy": "Every effective Input must contain a human-visible sprout, root, crown, or seedling; no pre-emergence exception is allowed.",
        "historical_base_count": len(inventory["sources"]),
        "excluded_count": len(rows),
        "effective_base_count": len(inventory["sources"]) - len(rows),
        "excluded_records_sha256": hashlib.sha256(canonical(rows)).hexdigest(),
        "excluded": rows,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({key: payload[key] for key in ("excluded_count", "effective_base_count")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
