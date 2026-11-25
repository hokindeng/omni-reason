#!/usr/bin/env python3
"""Derive the uncapped Task 279 Full plan from exact canonical Raw."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.multitask_full_plan import (  # noqa: E402
    canonical_sha256,
    derive_full_plan,
    validate_full_plan,
)


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"JSON is not an object: {path}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-inventory", type=Path, required=True)
    parser.add_argument("--annotation-repository", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    inventory = _read_json(args.raw_inventory.resolve())
    digest_input = dict(inventory)
    digest = digest_input.pop("raw_inventory_sha256", None)
    if (
        inventory.get("schema_version") != "task279-canonical-raw-inventory/1"
        or inventory.get("trajectory_count") != 204
        or inventory.get("annotation_count") != 9
        or inventory.get("valid") is not True
        or digest != canonical_sha256(digest_input)
    ):
        raise ValueError("canonical Raw inventory has the wrong contract")
    source_objects = [
        item for item in inventory["objects"] if item["role"] == "trajectory_hdf5"
    ]
    annotations = {
        item["task_family"]: item
        for item in inventory["objects"]
        if item["role"] == "official_sidecar_annotation"
    }
    plan = derive_full_plan(
        source_objects=source_objects,
        annotation_objects=annotations,
        annotation_directory=(
            args.annotation_repository.resolve() / "annotation/mobile_manipulation"
        ),
        raw_inventory_sha256=digest,
    )
    validate_full_plan(plan)
    output = args.output.resolve()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"refusing existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "source_episode_count": plan["source_episode_count"],
                "official_segment_count": plan["official_segment_count"],
                "structural_exclusion_count": plan["structural_exclusion_count"],
                "expected_full_units": plan["expected_full_units"],
                "full_plan_sha256": plan["full_plan_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
