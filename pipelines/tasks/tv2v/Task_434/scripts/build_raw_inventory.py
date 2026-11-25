#!/usr/bin/env python3
"""Build and commit Task 434's canonical 30-object Raw inventory."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.raw_inventory import (  # noqa: E402
    RawInventoryError,
    build_raw_inventory,
)
from src.pipeline.source import CatalogError  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="committed canonical Task 434 source-manifest JSONL",
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        required=True,
        help="audit payload committed with --manifest",
    )
    parser.add_argument(
        "--acquisition-receipt",
        type=Path,
        required=True,
        help="committed exact-VersionId Task 434 Raw acquisition receipt",
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        required=True,
        help="local root containing the manifest's modality/year HDF5 paths",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help=(
            "inventory JSON in an existing directory, without '..'; its sibling "
            "<name>.commit.json is the atomic commit point"
        ),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        result = build_raw_inventory(
            args.manifest,
            args.audit_output,
            args.acquisition_receipt,
            args.dataset_root,
            args.output,
        )
    except (CatalogError, RawInventoryError) as error:
        raise SystemExit(str(error)) from error
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
