#!/usr/bin/env python3
"""Build the deterministic Task 311 annotation/candidate inventory."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path


TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.source import NExTQASource  # noqa: E402
from src.pipeline.composite_raw import load_inventory  # noqa: E402
from src.pipeline.source_screening import load_source_screening  # noqa: E402


def write_same_or_fail(path: Path, payload: bytes) -> None:
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"Refusing to overwrite different inventory: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as target:
        target.write(payload)
        target.flush()
        os.fsync(target.fileno())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-media", action="store_true")
    parser.add_argument("--raw-inventory", type=Path)
    parser.add_argument("--source-screening", type=Path)
    parser.add_argument("--allow-fixture-counts", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    raw_inventory = (
        None
        if args.raw_inventory is None
        else load_inventory(args.raw_inventory.resolve())
    )
    screening = (
        None
        if args.source_screening is None
        else load_source_screening(
            args.source_screening.resolve(),
            raw_inventory=raw_inventory,
        )
    )
    source = NExTQASource(
        args.dataset_root.resolve(),
        require_official_counts=not args.allow_fixture_counts,
        require_media=args.require_media,
        source_screening=screening,
    )
    report = source.inventory_report()
    payload = json.dumps(
        report,
        ensure_ascii=False,
        indent=2,
        sort_keys=True,
    ).encode("utf-8") + b"\n"
    write_same_or_fail(args.output.resolve(), payload)
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "schema",
                    "candidate_count",
                    "eligible_video_count",
                    "split_counts",
                    "question_family_counts",
                    "question_type_counts",
                    "selection_sha256",
                    "inventory_sha256",
                )
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileExistsError, OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(2) from None
