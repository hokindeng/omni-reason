#!/usr/bin/env python3
"""Verify and report the complete frozen Task_450 source census."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src import config
from src.assets import (
    load_asset_inventory_manifest,
    load_census,
    load_population,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True)
    parser.add_argument("--asset-inventory", required=True)
    args = parser.parse_args()
    census = load_census()
    asset_manifest = load_asset_inventory_manifest()
    population = load_population(
        str(Path(args.source_root).resolve()),
        str(Path(args.asset_inventory).resolve()),
    )
    variants = Counter(
        config.trajectory_variant_for_uid(record.uid) for record in population
    )
    report = OrderedDict(
        [
            ("schema", "task450-source-inventory/2"),
            ("dataset_revision", census["dataset_revision"]),
            ("record_count", len(population)),
            ("license_filter", "license == by"),
            ("ordering", census["ordering"]),
            ("uid_list_sha256_lf", census["uid_list_sha256_lf"]),
            (
                "uid_path_inventory_sha256_tsv_lf",
                census["uid_path_inventory_sha256_tsv_lf"],
            ),
            ("index_bundle_sha256", census["index_bundle_sha256"]),
            ("asset_payload_bytes", asset_manifest["payload_bytes"]),
            (
                "asset_inventory_logical_sha256_tsv_lf",
                asset_manifest["logical_sha256_tsv_lf"],
            ),
            (
                "trajectory_variant_counts",
                OrderedDict((str(index), variants[index]) for index in range(8)),
            ),
            ("first_uid", population[0].uid),
            ("last_uid", population[-1].uid),
        ]
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
