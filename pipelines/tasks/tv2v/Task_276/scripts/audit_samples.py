#!/usr/bin/env python3
"""Audit a complete or explicitly bounded Task 276 output set."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

from core.base import validate_metadata  # noqa: E402
from pipeline.pipeline import sample_id, sha256_file  # noqa: E402
from pipeline.source import load_manifest  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pipeline-commit", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    args = parser.parse_args()
    records = load_manifest(args.manifest, 230)[: args.expected_count]
    fingerprints = set()
    for record in records:
        directory = args.output / sample_id(record["ordinal"])
        names = {path.name for path in directory.iterdir() if path.is_file()}
        if names != {"input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"}:
            raise SystemExit(f"four-file contract mismatch: {directory.name}")
        metadata = json.loads((directory / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(metadata, sample_id=directory.name, expected_commit=args.pipeline_commit, require_1_2=True)
        if sha256_file(directory / "input_video.mp4") != record["input_sha256"]:
            raise SystemExit(f"Input hash mismatch: {directory.name}")
        if sha256_file(directory / "target_video.mp4") != record["target_sha256"]:
            raise SystemExit(f"Target hash mismatch: {directory.name}")
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise SystemExit(f"duplicate fingerprint: {directory.name}")
        fingerprints.add(fingerprint)
    extra = [path.name for path in args.output.iterdir() if path.is_dir() and path.name not in {sample_id(r["ordinal"]) for r in records}]
    if extra:
        raise SystemExit(f"unexpected sample directories: {sorted(extra)}")
    print(json.dumps({"status": "PASS", "sample_count": len(records), "unique_fingerprints": len(fingerprints)}, sort_keys=True))


if __name__ == "__main__":
    main()
