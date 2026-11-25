#!/usr/bin/env python3
"""Build the finite Task_307 procedural source inventory for the frozen release."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.generator import config  # noqa: E402


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def build_source_inventory() -> dict[str, Any]:
    candidates = []
    for candidate_index in range(config.EXPECTED_FULL_SAMPLES):
        candidate_id = config.candidate_id(candidate_index)
        candidates.append(
            {
                "candidate_index": candidate_index,
                "seed": config.candidate_seed(candidate_index),
                "candidate_id": candidate_id,
                "source_uri": f"generator://{config.TASK_ID}/{candidate_id}",
                "sample_id": config.sample_id(candidate_index),
            }
        )
    identity = {
        "schema": "task307-procedural-source-inventory/1",
        "task_id": config.TASK_ID,
        "task_name": config.TASK_NAME,
        "pipeline_version": config.PIPELINE_VERSION,
        "candidate_order": "ascending-zero-based-index-without-filtering-or-replacement",
        "candidate_count": config.EXPECTED_FULL_SAMPLES,
        "candidate_index_range": [0, config.EXPECTED_FULL_SAMPLES - 1],
        "seed_range": [
            config.candidate_seed(0),
            config.candidate_seed(config.EXPECTED_FULL_SAMPLES - 1),
        ],
        "candidates": candidates,
    }
    return {
        **identity,
        "inventory_digest_sha256": hashlib.sha256(
            _canonical_bytes(identity)
        ).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output_path = Path(args.output)
    partial_path = output_path.with_name(f"{output_path.name}.partial")
    if output_path.exists() or partial_path.exists():
        parser.error("output and partial paths must both be absent")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    partial_path.write_text(
        json.dumps(build_source_inventory(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    partial_path.replace(output_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
