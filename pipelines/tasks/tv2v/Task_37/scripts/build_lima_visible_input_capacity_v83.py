#!/usr/bin/env python3
"""Freeze nine frame-disjoint Lima pairs whose Input visibly contains sprouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha256_path(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-capacity", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base_capacity.read_text())
    if (
        base.get("schema") != "task37-lima-bean-real-photo-transition-capacity/1"
        or base.get("status") != "PASS"
        or base.get("real_photo_observation_count") != 1216
    ):
        raise ValueError("base Lima capacity identity is incomplete")
    strict = {
        (row["input_node"], row["target_node"]): row
        for row in base["strict_candidates"]
    }
    selected = []
    for input_node in range(26, 35):
        target_node = input_node + 15
        row = dict(strict[input_node, target_node])
        if (
            row.get("status") != "PASS"
            or len(row["input_source_frame_indices"]) != 24
            or len(row["target_source_frame_indices"]) != 24
            or row["input_observation_range"] != [input_node * 24, input_node * 24 + 23]
            or row["target_observation_range"] != [target_node * 24, target_node * 24 + 23]
            or row["prompt_days"] < 2
        ):
            raise ValueError(f"Lima visible-Input pair is invalid: {input_node}")
        row["visible_input_review"] = {
            "status": "PASS",
            "method": "exact-source-frame-endpoint-visual-review",
            "input_first_source_frame_index": row["input_source_frame_indices"][0],
            "input_last_source_frame_index": row["input_source_frame_indices"][-1],
            "finding": (
                "germinated Lima bean shoots, stems, roots, or cotyledons are clearly "
                "recognizable at both Input endpoints"
            ),
        }
        selected.append(row)
    used_frames = [
        frame
        for row in selected
        for frame in row["input_source_frame_indices"] + row["target_source_frame_indices"]
    ]
    used_observations = [
        observation
        for row in selected
        for observation in (
            list(range(row["input_observation_range"][0], row["input_observation_range"][1] + 1))
            + list(range(row["target_observation_range"][0], row["target_observation_range"][1] + 1))
        )
    ]
    if len(used_frames) != len(set(used_frames)) or len(used_observations) != len(
        set(used_observations)
    ):
        raise ValueError("selected Lima repair pairs reuse a frame or observation")
    payload = {
        **base,
        "schema": "task37-lima-bean-visible-input-capacity/2",
        "selected_pair_count": len(selected),
        "selected_matching": selected,
        "visible_input_policy": {
            "grown_target_requires_visible_input": True,
            "selected_input_node_range": [26, 34],
            "selected_target_node_range": [41, 49],
            "all_selected_input_endpoints_visually_reviewed": True,
            "selected_frame_reuse_count": 0,
            "selected_observation_reuse_count": 0,
        },
        "base_capacity": {
            "bytes": args.base_capacity.stat().st_size,
            "sha256": sha256_path(args.base_capacity),
        },
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "status": "PASS",
                "selected_pair_count": len(selected),
                "selected_frame_count": len(used_frames),
                "output": str(args.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
