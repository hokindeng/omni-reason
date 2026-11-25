#!/usr/bin/env python3
"""Seal complete, disjoint Task 341 Full shard summaries into one run summary."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


SHARD_SCHEMA = "rv2v-task341-full-stream-shard-summary/1"
OUTPUT_SCHEMA = "rv2v-task341-full-stream-summary/1"


def write_create_only(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with temporary.open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-summary", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--registration-id", required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summaries = [json.loads(path.read_text(encoding="utf-8")) for path in args.shard_summary]
    if not summaries:
        raise ValueError("no shard summaries")
    shard_count = summaries[0].get("shard_count")
    indexes = {value.get("shard_index") for value in summaries}
    if shard_count != len(summaries) or indexes != set(range(shard_count)):
        raise ValueError("Full shard set is incomplete or duplicated")
    invariant_keys = (
        "registration_id", "producing_commit", "inventory_sha256",
        "preflight_eligible_indices_sha256", "candidate_count", "rejected_count",
        "rejected_reasons", "expected_full_sample_count",
    )
    baseline = summaries[0]
    for summary in summaries:
        if summary.get("schema_version") != SHARD_SCHEMA or summary.get("status") != "PASS":
            raise ValueError("Full shard is not PASS")
        if any(summary.get(key) != baseline.get(key) for key in invariant_keys):
            raise ValueError("Full shard run identity differs")
    if (
        baseline["registration_id"] != args.registration_id
        or baseline["producing_commit"] != args.producing_commit
        or baseline["expected_full_sample_count"] != args.expected_samples
    ):
        raise ValueError("registered Full identity differs")
    samples = [sample for summary in summaries for sample in summary["samples"]]
    samples.sort(key=lambda value: value["candidate_index"])
    sample_ids = [value["sample_id"] for value in samples]
    candidate_indices = [value["candidate_index"] for value in samples]
    if (
        len(samples) != args.expected_samples
        or len(sample_ids) != len(set(sample_ids))
        or len(candidate_indices) != len(set(candidate_indices))
    ):
        raise ValueError("sealed Full samples are incomplete or duplicated")
    output = {
        "schema_version": OUTPUT_SCHEMA,
        "status": "PASS",
        **{key: baseline[key] for key in invariant_keys},
        "shard_count": shard_count,
        "completed_sample_count": len(samples),
        "payload_object_count": sum(value["payload_object_count"] for value in summaries),
        "payload_bytes": sum(value["payload_bytes"] for value in summaries),
        "samples": samples,
    }
    write_create_only(args.output, output)
    print(json.dumps({
        "event": "full_sealed", "shards": shard_count, "samples": len(samples),
        "objects": output["payload_object_count"], "bytes": output["payload_bytes"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
