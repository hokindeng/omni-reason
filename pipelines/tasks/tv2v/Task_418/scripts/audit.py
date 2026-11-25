#!/usr/bin/env python3
"""Audit all current local Task 418 samples and emit a create-only report."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

TASK_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = TASK_ROOT.parents[2]
sys.path.insert(0, str(TASK_ROOT))

from core import validate_metadata_set  # noqa: E402
from src.pipeline.config import INVENTORY_RELATIVE_PATH  # noqa: E402
from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.media import validate_sample_directory  # noqa: E402
from src.pipeline.pipeline import validate_candidate_metadata  # noqa: E402
from src.pipeline.source import validate_raw_archive  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inventory", type=Path, default=TASK_ROOT / INVENTORY_RELATIVE_PATH)
    parser.add_argument("--raw-root", type=Path, default=TASK_ROOT / "raw_subset")
    parser.add_argument("--output-root", type=Path, default=TASK_ROOT / "validation")
    parser.add_argument("--report", type=Path, default=TASK_ROOT / "reports" / "audit.json")
    args = parser.parse_args()
    commit = subprocess.run(
        ["git", "-C", str(REPOSITORY_ROOT), "rev-parse", "HEAD"], check=True,
        capture_output=True, text=True, encoding="utf-8",
    ).stdout.strip()
    inventory, candidates = load_inventory(args.inventory)
    sample_dirs = sorted(
        path for path in args.output_root.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    expected_ids = [candidate.sample_id for candidate in candidates]
    if [path.name for path in sample_dirs] != expected_ids:
        raise ValueError("local Pilot sample directories differ from the frozen inventory")
    records = []
    fingerprints = []
    for path, candidate in zip(sample_dirs, candidates, strict=True):
        raw_record = validate_raw_archive(args.raw_root, candidate)
        metadata, input_facts, target_facts = validate_sample_directory(path, expected_commit=commit)
        validate_candidate_metadata(metadata, candidate, raw_record["sha256"])
        fingerprints.append(metadata["identity"]["sample_fingerprint"])
        records.append({
            "sample_id": path.name,
            "fingerprint": fingerprints[-1],
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "input_bytes": input_facts.bytes,
            "target_bytes": target_facts.bytes,
            "quality": metadata["optional"]["quality"],
        })
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("duplicate sample fingerprint")
    metadata_result = validate_metadata_set(
        [path / "metadata.json" for path in sample_dirs], expected_commit=commit, require_1_2=True
    )
    report = {
        "schema": "task418-local-pilot-audit/1",
        "pipeline_commit": commit,
        "source_inventory_digest": inventory["inventory_digest"],
        "sample_count": len(records),
        "duplicate_fingerprint_count": 0,
        "metadata_audit": metadata_result,
        "samples": records,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    if args.report.exists():
        existing = json.loads(args.report.read_text(encoding="utf-8"))
        if existing != report:
            raise FileExistsError(f"refusing to overwrite differing report: {args.report}")
    else:
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sample_count": len(records), "duplicate_fingerprint_count": 0}, indent=2))


if __name__ == "__main__":
    main()
