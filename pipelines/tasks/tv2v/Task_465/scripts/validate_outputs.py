#!/usr/bin/env python3
"""Independently validate Task 465 local, Validation, or Full samples."""

from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.pipeline.config import RAW_INVENTORY_SHA256  # noqa: E402
from src.pipeline.inventory import load_candidates  # noqa: E402
from src.pipeline.media import FOUR_FILES  # noqa: E402
from src.pipeline.pipeline import validate_sample_directory  # noqa: E402


def parse_indices(value: str) -> tuple[int, ...]:
    try:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("indices must be comma-separated integers") from exc
    if not result or len(result) != len(set(result)):
        raise argparse.ArgumentTypeError("indices must be non-empty and unique")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--sample-indices", type=parse_indices)
    parser.add_argument("--shard-index", type=int)
    parser.add_argument("--num-shards", type=int)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.expected_commit):
        parser.error("--expected-commit must be a full lowercase SHA")
    if args.report is not None and args.report.exists():
        raise FileExistsError("refusing to overwrite an existing validation report")
    if (args.shard_index is None) != (args.num_shards is None):
        parser.error("--shard-index and --num-shards must be supplied together")
    if args.sample_indices is not None and args.num_shards is not None:
        parser.error("explicit indices and shard selection are mutually exclusive")

    _, selected = load_candidates(
        selected_indices=(set(args.sample_indices) if args.sample_indices else None),
        shard_index=args.shard_index,
        num_shards=args.num_shards,
    )
    expected_names = {candidate.sample_id for candidate in selected}
    actual_names = {path.name for path in args.output_root.iterdir() if path.is_dir()}
    if actual_names != expected_names:
        raise ValueError(
            f"output sample directories differ: missing={sorted(expected_names-actual_names)}, "
            f"extra={sorted(actual_names-expected_names)}"
        )

    fingerprints: set[str] = set()
    records = []
    for candidate in selected:
        sample_dir = args.output_root / candidate.sample_id
        metadata, metrics = validate_sample_directory(
            sample_dir,
            expected_commit=args.expected_commit,
            expected_candidate=candidate,
        )
        if metadata["optional"]["raw_inventory_sha256"] != RAW_INVENTORY_SHA256:
            raise ValueError(f"wrong Raw inventory binding: {candidate.sample_id}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate sample fingerprint: {candidate.sample_id}")
        fingerprints.add(fingerprint)
        records.append(
            {
                "sample_id": candidate.sample_id,
                "candidate_ordinal": candidate.ordinal,
                "source_id": candidate.source_id,
                "fingerprint": fingerprint,
                "payload_bytes": sum(
                    (sample_dir / name).stat().st_size for name in FOUR_FILES
                ),
                "machine_metrics": metrics,
                "status": "PASS",
            }
        )
    report = {
        "schema": "task465-output-validation/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "raw_inventory_sha256": RAW_INVENTORY_SHA256,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "payload_bytes": sum(record["payload_bytes"] for record in records),
        "unique_fingerprint_count": len(fingerprints),
        "validated_at_utc": datetime.now(timezone.utc).isoformat(),
        "samples": records,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    print(payload, end="")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
