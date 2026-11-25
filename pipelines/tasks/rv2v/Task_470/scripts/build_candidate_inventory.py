#!/usr/bin/env python3
"""Freeze Task 470's one-candidate-per-eligible-episode inventory."""

# ruff: noqa: E402 -- the standalone script adds its pipeline root before imports.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.inventory import write_candidate_inventory
from src.pipeline.source import build_candidate_inventory, validate_source_provenance


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-hdf5", type=Path, required=True)
    parser.add_argument(
        "--source-inventory",
        type=Path,
        default=PIPELINE_ROOT / "verification" / "source_inventory.json",
    )
    parser.add_argument("--source-provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    provenance = validate_source_provenance(
        args.source_provenance.resolve(),
        args.source_hdf5.resolve(),
        verify_hdf5_sha256=True,
    )
    record = build_candidate_inventory(
        hdf5_path=args.source_hdf5.resolve(),
        source_inventory_path=args.source_inventory.resolve(),
        fixture_mode=False,
        source_hdf5_sha256=provenance["hdf5_sha256"],
    )
    digest = write_candidate_inventory(args.output.resolve(), record)
    print(
        json.dumps(
            {
                "status": "PASS",
                "output": str(args.output.resolve()),
                "candidate_count": record["candidate_count"],
                "excluded_episode_count": record["excluded_episode_count"],
                "inventory_sha256": digest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
