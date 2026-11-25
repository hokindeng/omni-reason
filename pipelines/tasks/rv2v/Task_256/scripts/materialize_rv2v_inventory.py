#!/usr/bin/env python3
"""Rebind the sealed 850-scene TV2V census to Task 256's RV2V config."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
if str(TASK_ROOT) not in sys.path:
    sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.catalog import build_inventory, canonical_sha256  # noqa: E402

SOURCE_INVENTORY_SHA256 = (
    "7a11513740e9813acd5554ce60d8b82b4941f8205ffa1d7c0f41ef721452ede3"
)
SOURCE_INVENTORY_DIGEST = (
    "3813ca047ae90c8bc9b48aea5bea13e69372484dda93d7f2379c9e5a8dfe866f"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--additional-raw", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if sha256_file(args.source_inventory) != SOURCE_INVENTORY_SHA256:
        raise ValueError("sealed TV2V source inventory byte identity drift")
    source = json.loads(args.source_inventory.read_text(encoding="utf-8"))
    if (
        source.get("inventory_digest") != SOURCE_INVENTORY_DIGEST
        or source.get("inventory_digest")
        != canonical_sha256(
            {key: value for key, value in source.items() if key != "inventory_digest"}
        )
        or source.get("task")
        != {
            "id": "Task_256",
            "name": "lane_topology_annotation",
            "modality": "v2v",
        }
        or source.get("scene_count") != 850
        or source.get("candidate_count") != 1712
        or source.get("output_frame_count") != 132931
    ):
        raise ValueError("sealed TV2V population contract drift")

    additional = json.loads(args.additional_raw.read_text(encoding="utf-8"))
    if additional.get("schema") != "rv2v-task256-additional-raw/1":
        raise ValueError("unsupported additional Raw record")
    raw_rows = {
        (str(row["split"]), str(row["segment_id"])): row
        for row in additional["scenes"]
    }
    if len(raw_rows) != len(additional["scenes"]):
        raise ValueError("duplicate additional Raw scene")

    found: set[tuple[str, str]] = set()
    rows = []
    for source_row in source["scenes"]:
        row = dict(source_row)
        key = (str(row["split"]), str(row["segment_id"]))
        if key in raw_rows:
            record = raw_rows[key]
            if row["av2_log_id"] != record["av2_log_id"]:
                raise ValueError(f"additional Raw AV2 identity drift: {key}")
            if "raw_identity" in row:
                raise ValueError(f"additional Raw would replace an existing identity: {key}")
            row["raw_identity"] = record["raw_identity"]
            found.add(key)
        rows.append(row)
    if found != set(raw_rows):
        raise ValueError("additional Raw record names a scene outside the census")

    inventory = build_inventory(rows, complete_population=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(inventory, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256_file(args.output),
                "inventory_digest": inventory["inventory_digest"],
                "scene_count": inventory["scene_count"],
                "candidate_count": inventory["candidate_count"],
                "raw_identity_scene_count": sum(
                    "raw_identity" in row for row in inventory["scenes"]
                ),
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
