#!/usr/bin/env python3
"""Build the deterministic pre-quality SDSD/DID 60-frame inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import DID_TEST_LIST_URL, DID_TRAIN_LIST_URL  # noqa: E402
from src.pipeline.inventory import (  # noqa: E402
    build_inventory,
    discover_did_zip,
    discover_sdsd_archives,
    discover_sdsd_root,
    load_official_did_splits,
    write_inventory,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Audit Task 135 SDSD/DID pairing, official splits, consecutive runs, and "
            "non-overlapping 60-frame candidates without decoding pixels"
        )
    )
    parser.add_argument("--did-zip", type=Path)
    sdsd = parser.add_mutually_exclusive_group()
    sdsd.add_argument("--sdsd-root", type=Path)
    sdsd.add_argument(
        "--sdsd-indoor-archive",
        type=Path,
        help="Final .zip volume of the SDSD indoor multivolume archive",
    )
    parser.add_argument(
        "--sdsd-outdoor-archive",
        type=Path,
        help="Final .zip volume; required with --sdsd-indoor-archive",
    )
    parser.add_argument("--seven-zip", default="7z")
    parser.add_argument("--did-train-list", default=DID_TRAIN_LIST_URL)
    parser.add_argument("--did-test-list", default=DID_TEST_LIST_URL)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.sdsd_indoor_archive is None and args.sdsd_outdoor_archive is not None:
        raise SystemExit("--sdsd-outdoor-archive requires --sdsd-indoor-archive")
    if args.sdsd_indoor_archive is not None and args.sdsd_outdoor_archive is None:
        raise SystemExit("--sdsd-indoor-archive requires --sdsd-outdoor-archive")
    if (
        args.did_zip is None
        and args.sdsd_root is None
        and args.sdsd_indoor_archive is None
    ):
        raise SystemExit(
            "provide --did-zip, --sdsd-root, or both SDSD archive arguments"
        )
    groups = []
    if args.sdsd_root is not None:
        groups.append(discover_sdsd_root(args.sdsd_root))
    if args.sdsd_indoor_archive is not None:
        groups.append(
            discover_sdsd_archives(
                args.sdsd_indoor_archive,
                args.sdsd_outdoor_archive,
                seven_zip=args.seven_zip,
            )
        )
    if args.did_zip is not None:
        train_ids, test_ids = load_official_did_splits(
            args.did_train_list, args.did_test_list
        )
        groups.append(discover_did_zip(args.did_zip, train_ids, test_ids))
    inventory = build_inventory(groups)
    payload = inventory.to_dict()
    if args.output is not None:
        write_inventory(inventory, args.output)
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "schema_version",
                    "sequence_count",
                    "accepted_sequence_count",
                    "excluded_sequence_count",
                    "candidate_window_count_before_quality_exclusions",
                    "summaries",
                )
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
