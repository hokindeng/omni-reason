#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline.pipeline import _validate_sample  # noqa: E402


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    samples = sorted(
        path
        for path in args.output_dir.iterdir()
        if path.is_dir() and not path.name.startswith(".")
    )
    if not samples:
        raise SystemExit("no sample directories found")
    fingerprints: set[str] = set()
    records = []
    for sample in samples:
        metadata = _validate_sample(sample, args.expected_commit)
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate fingerprint: {fingerprint}")
        fingerprints.add(fingerprint)
        records.append(
            {
                "sample_id": sample.name,
                "fingerprint": fingerprint,
                "files": {
                    name: {
                        "bytes": (sample / name).stat().st_size,
                        "sha256": sha256(sample / name),
                    }
                    for name in sorted(
                        {
                            "input_video.mp4",
                            "target_video.mp4",
                            "prompt.txt",
                            "metadata.json",
                        }
                    )
                },
                "risk_actor_frame_counts": metadata["optional"][
                    "risk_actor_frame_counts"
                ],
                "minimum_ttc_seconds": metadata["optional"]["minimum_ttc_seconds"],
            }
        )
    report = {
        "schema": "task438-validation-audit/1",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "samples": records,
        "valid": True,
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")


if __name__ == "__main__":
    main()
