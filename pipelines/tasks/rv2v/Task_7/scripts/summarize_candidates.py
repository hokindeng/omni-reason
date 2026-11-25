#!/usr/bin/env python3
"""Measure exact ZIP-member byte tails for the Task 7 candidate roster."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.census import canonical_json_bytes, distribution  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = manifest["candidates"]
    rows = []
    type_values: dict[str, list[int]] = {
        "prompt": [],
        "input": [],
        "target": [],
        "reference": [],
    }
    shard_counts: Counter[int] = Counter()
    for candidate in candidates:
        member_bytes = {
            kind: int(candidate["members"][kind]["bytes"])
            for kind in type_values
        }
        for kind, value in member_bytes.items():
            type_values[kind].append(value)
        total = sum(member_bytes.values())
        rows.append(
            {
                "source_sample_id": candidate["source_sample_id"],
                "shard": int(candidate["shard"]),
                "payload_bytes": total,
                "members": member_bytes,
            }
        )
        shard_counts[int(candidate["shard"])] += 1
    rows.sort(key=lambda row: (-row["payload_bytes"], row["source_sample_id"]))
    result = {
        "schema_version": "task7-refvideo6m-candidate-byte-summary/1",
        "candidate_identity_sha256": manifest["candidate_identity_sha256"],
        "candidate_count": len(rows),
        "source_payload_bytes": sum(row["payload_bytes"] for row in rows),
        "payload_bytes": distribution(row["payload_bytes"] for row in rows),
        "member_bytes": {
            kind: distribution(values) for kind, values in type_values.items()
        },
        "shard_candidate_count": distribution(shard_counts.values()),
        "largest_candidates": rows[:10],
        "measurement_boundary": (
            "ZIP central-directory uncompressed member sizes; excludes generated "
            "metadata overhead and does not establish decoded frame/time properties"
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(result))
    temporary.replace(args.output)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
