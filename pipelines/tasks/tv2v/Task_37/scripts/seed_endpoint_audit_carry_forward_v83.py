#!/usr/bin/env python3
"""Carry forward exact content-equivalent Task 37 endpoint thumbnails."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil


ROLES = ("input_first", "input_last", "target_first", "target_last")


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def endpoint_frame(source: dict, role: str) -> dict:
    frames = source["input_frames"] if role.startswith("input") else source["target_frames"]
    return frames[0] if role.endswith("first") else frames[-1]


def identity(frame: dict) -> dict:
    return {
        key: frame[key]
        for key in ("relative_key", "version_id", "bytes", "sha256")
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--prior-audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = json.loads(args.inventory.read_text())
    prior = json.loads(args.prior_audit.read_text())
    prior_root = args.prior_audit.parent
    prior_rows = {
        (row["source_id"], row["role"]): row for row in prior["rows"]
    }
    args.output.mkdir(parents=True, exist_ok=False)
    frame_root = args.output / "frames"
    frame_root.mkdir()
    rows = []
    for source in inventory["sources"]:
        carried_roles = []
        for role in ROLES:
            prior_row = prior_rows.get((source["source_id"], role))
            if prior_row is None:
                continue
            expected = identity(endpoint_frame(source, role))
            if prior_row["frame"] != expected:
                raise ValueError(
                    f"content drift forbids carry-forward: {source['source_id']} {role}"
                )
            source_path = prior_root / prior_row["thumbnail"]
            destination = frame_root / f"{source['index']:09d}-{role}.jpg"
            shutil.copy2(source_path, destination)
            carried_roles.append(role)
            rows.append(
                {
                    "index": source["index"],
                    "source_id": source["source_id"],
                    "role": role,
                    "frame": expected,
                    "thumbnail": str(destination.relative_to(args.output)),
                    "thumbnail_sha256": sha256_path(destination),
                }
            )
        if carried_roles and carried_roles != list(ROLES):
            raise ValueError(f"partial source carry-forward is forbidden: {source['source_id']}")
    payload = {
        "schema": "task37-endpoint-audit-content-carry-forward/1",
        "status": "PASS",
        "policy": "same source_id plus exact relative_key, VersionId, bytes, and SHA-256",
        "inventory_sample_count": len(inventory["sources"]),
        "carried_source_count": len(rows) // 4,
        "carried_endpoint_count": len(rows),
        "fresh_source_count": len(inventory["sources"]) - len(rows) // 4,
        "fresh_endpoint_count": len(inventory["sources"]) * 4 - len(rows),
        "rows": rows,
    }
    report = args.output / "carry-forward.json"
    report.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(json.dumps({key: payload[key] for key in (
        "status", "carried_source_count", "carried_endpoint_count",
        "fresh_source_count", "fresh_endpoint_count"
    )}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
