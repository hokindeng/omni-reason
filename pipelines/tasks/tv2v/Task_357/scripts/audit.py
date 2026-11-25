#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.config import TASK_ID, TASK_NAME
from src.pipeline.pipeline import validate_task_sample


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-ordinals")
    args = parser.parse_args()

    directories = sorted((path for path in args.output_dir.iterdir() if path.is_dir()), key=lambda path: path.name.encode("utf-8"))
    expected = None
    if args.expected_ordinals:
        ordinals = [int(value) for value in args.expected_ordinals.split(",")]
        if len(ordinals) != len(set(ordinals)):
            parser.error("--expected-ordinals must be unique")
        expected = [f"{TASK_ID}_{TASK_NAME}_{ordinal:09d}" for ordinal in sorted(ordinals)]
        if [path.name for path in directories] != expected:
            raise SystemExit("output sample set differs from expected ordinals")

    rows = []
    sources = set()
    fingerprints = set()
    for directory in directories:
        metadata = validate_task_sample(directory, args.expected_commit)
        source_id = metadata["source"]["sample_id"]
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if source_id in sources or fingerprint in fingerprints:
            raise SystemExit("duplicate source ID or sample fingerprint")
        sources.add(source_id)
        fingerprints.add(fingerprint)
        rows.append(
            {
                "sample_id": directory.name,
                "source_id": source_id,
                "frames": metadata["media"]["input"]["num_frames"],
                "fps": metadata["media"]["input"]["fps"],
                "width": metadata["media"]["input"]["width"],
                "height": metadata["media"]["input"]["height"],
                "decoded_psnr_db": metadata["optional"]["decoded_input_target_psnr_db"],
                "fingerprint": fingerprint,
            }
        )
    if not rows:
        raise SystemExit("output set is empty")
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    report = {
        "schema_version": "task357-output-audit/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "sample_count": len(rows),
        "object_count": len(rows) * 4,
        "unique_source_count": len(sources),
        "unique_fingerprint_count": len(fingerprints),
        "output_inventory_sha256": digest,
        "samples": rows,
    }
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
