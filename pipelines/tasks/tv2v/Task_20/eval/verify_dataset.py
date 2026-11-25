#!/usr/bin/env python3
"""Dataset-level Metadata 1.2 and Task 20 alignment verifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from core.base import sample_fingerprint, validate_metadata_set
from src.pipeline.config import (
    CANONICAL_SOURCE_SPLIT,
    DATASET_DIRECTORY,
    EXPECTED_TRAIN_SEQUENCES,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import preflight_raw, validate_task_relationship


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument(
        "--raw-root",
        type=Path,
        help="Optional extracted VSCrowd root for source-to-global-ID verification.",
    )
    parser.add_argument(
        "--expect-full",
        action="store_true",
        help="Require all 497 canonical train candidates and continuous global IDs.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    root = args.dataset_root
    if not root.is_dir():
        print(f"dataset root does not exist: {root}", file=sys.stderr)
        return 1
    samples = sorted(
        (path for path in root.iterdir() if path.is_dir()), key=lambda path: path.name
    )
    if not samples:
        print(f"dataset root contains no sample directories: {root}", file=sys.stderr)
        return 1
    if any(path.is_file() for path in root.iterdir()):
        print("dataset root contains unexpected non-directory entries", file=sys.stderr)
        return 1

    expected_ids_by_source: dict[str, str] = {}
    if args.raw_root:
        candidates, _ = preflight_raw(args.raw_root)
        expected_ids_by_source = {
            candidate.sequence_id: (
                f"{DATASET_DIRECTORY}_{candidate.canonical_position:09d}"
            )
            for candidate in candidates
            if candidate.canonical_position is not None
        }
    if args.expect_full:
        if not args.raw_root:
            print("--expect-full requires --raw-root", file=sys.stderr)
            return 1
        if len(samples) != EXPECTED_TRAIN_SEQUENCES:
            print(
                f"full dataset must contain {EXPECTED_TRAIN_SEQUENCES} samples, found {len(samples)}",
                file=sys.stderr,
            )
            return 1
        expected_full_ids = set(expected_ids_by_source.values())
        if {sample.name for sample in samples} != expected_full_ids:
            print(
                "full dataset sample IDs differ from the canonical train map",
                file=sys.stderr,
            )
            return 1

    try:
        metadata_audit = validate_metadata_set(
            [sample / "metadata.json" for sample in samples],
            expected_commit=args.expected_commit,
        )
    except Exception as exc:  # noqa: BLE001 - audit boundary reports exact failure.
        print(f"metadata set failed: {exc}", file=sys.stderr)
        return 1

    fingerprints: set[str] = set()
    source_ids: set[str] = set()
    total_payload_bytes = 0
    for sample in samples:
        try:
            validate_task_relationship(sample, expected_commit=args.expected_commit)
            metadata = json.loads(
                (sample / "metadata.json").read_text(encoding="utf-8")
            )
        except Exception as exc:  # noqa: BLE001 - audit boundary reports exact failure.
            print(f"{sample.name}: {exc}", file=sys.stderr)
            return 1
        if metadata["task"] != {
            "id": TASK_ID,
            "name": TASK_NAME,
            "modality": "v2v",
        }:
            print(f"{sample.name}: unexpected task metadata", file=sys.stderr)
            return 1
        if metadata["source"]["split"] != CANONICAL_SOURCE_SPLIT:
            print(
                f"{sample.name}: held-out test source is not canonical", file=sys.stderr
            )
            return 1
        source_id = metadata["source"]["sample_id"]
        if (
            expected_ids_by_source
            and expected_ids_by_source.get(source_id) != sample.name
        ):
            print(
                f"{sample.name}: source-to-global-ID mapping is wrong", file=sys.stderr
            )
            return 1
        if source_id in source_ids:
            print(f"{sample.name}: duplicate source sequence", file=sys.stderr)
            return 1
        source_ids.add(source_id)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint != sample_fingerprint(metadata) or fingerprint in fingerprints:
            print(
                f"{sample.name}: invalid or duplicate logical fingerprint",
                file=sys.stderr,
            )
            return 1
        fingerprints.add(fingerprint)
        total_payload_bytes += sum(path.stat().st_size for path in sample.iterdir())

    print(
        json.dumps(
            {
                "schema_version": "task20-vscrowd-dataset-audit/1",
                "samples": len(samples),
                "objects": len(samples) * 4,
                "payload_bytes": total_payload_bytes,
                "unique_sources": len(source_ids),
                "unique_fingerprints": len(fingerprints),
                "expected_commit": args.expected_commit,
                "metadata_audit": metadata_audit,
                "expect_full": args.expect_full,
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
