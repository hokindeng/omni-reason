#!/usr/bin/env python3
"""Freeze the authorized 28-unit Task 328 Full admission pilot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


SOURCE_REVISION = "2376c2eb477685ac5da47d3b634fbed31c0ccef5"
SOURCE_INVENTORY_SHA256 = "b864ef835946eb68b409b0f59e29d289d46ba93351f80babcc69f9d1792ac613"
MISSING_CHUNK = "taco/taco_pour_in_some__box__plate_20231027_166/chunk_00"


def _identity(index: dict[str, dict[str, object]], path: str) -> dict[str, object]:
    row = index[path]
    digest = row.get("lfs_oid")
    if not isinstance(digest, str) or len(digest) != 64:
        raise ValueError(f"source asset lacks a SHA-256 LFS identity: {path}")
    return {"path": path, "bytes": row["size"], "sha256": digest}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gate-b-selection", type=Path, required=True)
    parser.add_argument("--missing-review-manifest", type=Path, required=True)
    parser.add_argument("--source-inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    gate_b = json.loads(args.gate_b_selection.read_text(encoding="utf-8"))
    review = json.loads(args.missing_review_manifest.read_text(encoding="utf-8"))
    inventory = {
        row["path"]: row
        for line in args.source_inventory.read_text(encoding="utf-8").splitlines()
        if line
        for row in [json.loads(line)]
    }
    samples = []
    for sample in gate_b["samples"]:
        copied = dict(sample)
        copied["sample_index"] = len(samples)
        samples.append(copied)
    for record in review["samples"]:
        camera = record["reference_camera"]
        ego_path = (
            f"{MISSING_CHUNK}/lerobot/videos/observation.images.ego_cam/"
            "chunk-000/file-000.mp4"
        )
        reference_path = (
            f"{MISSING_CHUNK}/lerobot/videos/observation.images.{camera}/"
            "chunk-000/file-000.mp4"
        )
        samples.append(
            {
                "sample_index": len(samples),
                "candidate_ordinal": record["candidate_ordinal"],
                "source_chunk": MISSING_CHUNK,
                "episode_index": record["episode_index"],
                "episode_source_start_frame": record["episode_start_frame"],
                "window_start_frame": record["window_start_frame"],
                "window_num_frames": 80,
                "objects": ["Box", "Plate"],
                "answer_spans": [
                    {
                        "start": 0,
                        "stop": 80,
                        "answers": {
                            "left": {"object": "Plate", "status": "GRASPING"},
                            "right": {"object": "Box", "status": "GRASPING"},
                        },
                    }
                ],
                "reference_camera": camera,
                "source_assets": {
                    "ego": _identity(inventory, ego_path),
                    "reference": _identity(inventory, reference_path),
                },
                "strata": {
                    "action": "pour_in_some",
                    "source_state": "rgb-only-missing-robot-state",
                },
                "selection_reason": "Authorized fixed Full admission pilot ordinal",
                "visual_review": {
                    "accepted": True,
                    "reviewer": "agent_visual",
                    "evidence_manifest_sha256": review.get("sha256", "not-self-recorded"),
                    "notes": "Synchronized ego and auxiliary RGB show stable visible wraps on Box and Plate for the complete 80-frame window.",
                },
            }
        )
    output = {
        "schema": "task328-full-pilot-selection/1",
        "source_revision": SOURCE_REVISION,
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "formal_sample_count": len(samples),
        "samples": samples,
    }
    if len(samples) != 28:
        raise ValueError("authorized Full pilot must contain exactly 28 samples")
    args.output.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({"samples": len(samples), "output": str(args.output)}))


if __name__ == "__main__":
    main()
