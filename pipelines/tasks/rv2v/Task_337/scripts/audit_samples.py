#!/usr/bin/env python3
"""Audit generated Task 337 samples and source-backed label agreement."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
REPOSITORY = ROOT.parents[2]
sys.path.insert(0, str(REPOSITORY))
sys.path.insert(0, str(ROOT))

from core.base import sha256_file, validate_sample
from src.pipeline.render import audit_overlay_pair
from src.pipeline.source import load_inventory


def canonical_json(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    inventory = load_inventory(args.inventory) if args.inventory else None
    expected_by_source = (
        {item["episode_id"]: item for item in inventory["candidates"]}
        if inventory else None
    )
    records = []
    fingerprints = set()
    sources = set()
    for directory in sorted(item for item in args.output.iterdir() if item.is_dir()):
        validate_sample(directory, args.expected_commit)
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in sources:
            raise ValueError("duplicate fingerprint or source episode")
        fingerprints.add(fingerprint)
        sources.add(source_id)
        if expected_by_source is not None:
            candidate = expected_by_source.get(source_id)
            if candidate is None:
                raise ValueError(f"generated source is absent from inventory: {source_id}")
            optional = metadata["optional"]
            expected_bindings = {
                "raw_rating": candidate["rating"],
                "privacy_screening": candidate["privacy_audit"]["audit_id"],
                "source_qc_audit": candidate["source_qc"]["audit_id"],
                "dataset_split": candidate["split"],
                "split_group": candidate["split_group"],
            }
            if any(optional.get(key) != value for key, value in expected_bindings.items()):
                raise ValueError(f"generated source audit binding differs: {source_id}")
        audit = audit_overlay_pair(
            directory / "input_video.mp4",
            directory / "target_video.mp4",
            metadata["optional"]["overlay_bbox_xyxy"],
        )
        records.append(
            {
                "sample_id": directory.name,
                "source_id": source_id,
                "rating": metadata["optional"]["raw_rating"],
                "status": metadata["optional"]["completion_status"],
                "quality_score": metadata["optional"]["quality_score"],
                "dataset_split": metadata["optional"].get("dataset_split"),
                "privacy_screening": metadata["optional"].get("privacy_screening"),
                "source_qc_audit": metadata["optional"].get("source_qc_audit"),
                "pair_audit": audit,
                "files": {
                    name: {
                        "bytes": (directory / name).stat().st_size,
                        "sha256": sha256_file(directory / name),
                    }
                    for name in (
                        "input_video.mp4",
                        "target_video.mp4",
                        "prompt.txt",
                        "metadata.json",
                        "reference/rating_rubric.png",
                    )
                },
            }
        )
    if not records:
        raise ValueError("no generated samples")
    if expected_by_source is not None and sources != set(expected_by_source):
        raise ValueError("generated Full source set differs from complete inventory")
    report = {
        "schema_version": "task337-generation-audit/2",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "core_object_count": len(records) * 4,
        "reference_object_count": len(records),
        "payload_object_count": len(records) * 5,
        "ratings": sorted(record["rating"] for record in records),
        "rating_counts": {
            str(rating): sum(record["rating"] == rating for record in records)
            for rating in range(10)
        },
        "split_counts": {
            split: sum(record["dataset_split"] == split for record in records)
            for split in ("train", "validation", "test")
        },
        "status_counts": {
            status: sum(record["status"] == status for record in records)
            for status in ("ROBOT FAILURE", "TASK FAILURE", "COMPLETED")
        },
        "records": records,
        "status": "PASS",
    }
    report["report_digest"] = hashlib.sha256(canonical_json(report)).hexdigest()
    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
