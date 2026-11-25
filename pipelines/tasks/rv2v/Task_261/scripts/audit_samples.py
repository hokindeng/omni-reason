#!/usr/bin/env python3
"""Read back and audit a local Task 261 Validation directory."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from src.pipeline import (  # noqa: E402
    decode_reference,
    load_selection,
    sha256_file,
    task261_sample_id,
    validate_generated_sample,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("sample_root", type=Path)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-samples", type=int, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    directories = sorted(
        path for path in args.sample_root.iterdir()
        if path.is_dir() and path.name.startswith("Task_261_")
    )
    if len(directories) != args.expected_samples:
        raise ValueError(
            f"expected {args.expected_samples} sample directories, found {len(directories)}"
        )
    if args.selection_manifest:
        expected = [
            task261_sample_id(item["source_id"])
            for item in load_selection(args.selection_manifest)
        ]
        observed = [path.name for path in directories]
        if observed != sorted(expected):
            raise ValueError("audited sample IDs differ from sealed selection")

    records = []
    for directory in directories:
        validation = validate_generated_sample(directory, args.expected_commit)
        metadata = json.loads(
            (directory / "metadata.json").read_text(encoding="utf-8")
        )
        source_objects = metadata["optional"]["source_objects"]
        if sha256_file(directory / "input_video.mp4") != source_objects["gray"]["sha256"]:
            raise ValueError(f"Input source identity differs: {directory.name}")
        if sha256_file(directory / "target_video.mp4") != source_objects["target"]["sha256"]:
            raise ValueError(f"Target source identity differs: {directory.name}")
        with tempfile.TemporaryDirectory(prefix="task261-audit-") as temporary:
            decoded = Path(temporary) / "first_frame.png"
            decode_reference(directory / "target_video.mp4", decoded)
            if sha256_file(decoded) != sha256_file(
                directory / "reference" / "first_frame.png"
            ):
                raise ValueError(f"Reference is not Target frame 0: {directory.name}")
        records.append(
            {
                "sample_id": directory.name,
                "sample_fingerprint": metadata["identity"]["sample_fingerprint"],
                "payload_object_count": validation["payload_object_count"],
                "valid": True,
            }
        )

    digest = hashlib.sha256(
        ("\n".join(record["sample_id"] for record in records) + "\n").encode()
    ).hexdigest()
    report = {
        "schema": "task261-validation-audit/1",
        "pipeline_commit": args.expected_commit,
        "sample_count": len(records),
        "sample_id_sha256": digest,
        "records": records,
        "status": "PASS",
    }
    encoded = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(encoded, encoding="utf-8")
    print(encoded, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
