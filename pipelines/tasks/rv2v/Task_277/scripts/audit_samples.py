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
from src.pipeline.inventory import load_multisource_bundle
from src.pipeline.pipeline import validate_task_sample


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples-root", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    bundle = load_multisource_bundle()
    candidates = {candidate.sample_id: candidate for candidate in bundle.candidates}
    directories = sorted(path for path in args.samples_root.iterdir() if path.is_dir())
    if not directories:
        raise SystemExit("sample set is empty")
    records = []
    fingerprints = set()
    source_ids = set()
    for directory in directories:
        if directory.name not in candidates:
            raise ValueError(
                f"sample is absent from frozen combined census: {directory.name}"
            )
        candidate = candidates[directory.name]
        metadata = validate_task_sample(directory, args.expected_commit, candidate)
        if metadata["task"] != {"id": TASK_ID, "name": TASK_NAME, "modality": "rv2v"}:
            raise ValueError(f"task identity mismatch: {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        source_id = metadata["source"]["sample_id"]
        if fingerprint in fingerprints or source_id in source_ids:
            raise ValueError("duplicate fingerprint or source window")
        fingerprints.add(fingerprint)
        source_ids.add(source_id)
        files = [path for path in directory.rglob("*") if path.is_file()]
        records.append(
            {
                "sample_id": directory.name,
                "source_id": source_id,
                "sequence": metadata["optional"]["sequence"],
                "source_dataset": metadata["optional"]["source_dataset"],
                "source_namespace": metadata["optional"]["source_namespace"],
                "combined_ordinal": metadata["optional"]["combined_ordinal"],
                "sample_fingerprint": fingerprint,
                "files": {
                    path.relative_to(directory).as_posix(): {
                        "bytes": path.stat().st_size,
                        "sha256": sha256_file(path),
                    }
                    for path in sorted(files)
                },
                "status": "PASS",
            }
        )
    result = {
        "schema": "task277-rv2v-sample-audit/1",
        "sample_count": len(records),
        "core_object_count": len(records) * 4,
        "reference_object_count": len(records),
        "payload_object_count": len(records) * 5,
        "expected_commit": args.expected_commit,
        "unique_source_count": len(source_ids),
        "unique_fingerprint_count": len(fingerprints),
        "records": records,
        "status": "PASS",
    }
    payload = json.dumps(result, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists() and args.output.read_text(encoding="utf-8") != payload:
            raise FileExistsError(
                f"refusing to overwrite different audit: {args.output}"
            )
        if not args.output.exists():
            args.output.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
