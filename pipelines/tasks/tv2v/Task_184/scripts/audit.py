#!/usr/bin/env python3
"""Decode and audit a Task_184 four-file output collection."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from core.base import validate_sample_directory
from src.pipeline.config import (
    EVENT_OUTPUT_INDEX,
    MINIMUM_CLEAR_NEGATIVE_DISTANCE_METERS,
    PROMPT,
    TASK_ID,
    TASK_NAME,
)
from src.pipeline.pipeline import appearance_overlap


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--full-decode", action="store_true")
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_root = args.output_root.resolve()
    directories = sorted(path for path in output_root.iterdir() if path.is_dir())
    expected_ids = [
        f"{TASK_ID}_{TASK_NAME}_{index:09d}" for index in range(args.expected_count)
    ]
    observed_ids = [path.name for path in directories]
    if observed_ids != expected_ids:
        raise ValueError("sample IDs are not the expected zero-based continuous range")

    fingerprints: set[str] = set()
    records: list[dict[str, Any]] = []
    label_counts = {"loop_closure": 0, "no_loop": 0}
    payload_bytes = 0
    for directory in directories:
        validation = validate_sample_directory(
            directory,
            expected_commit=args.expected_commit,
            expected_prompt=PROMPT,
            full_decode=args.full_decode,
        )
        metadata = validation["metadata"]
        fingerprint = metadata["identity"]["sample_fingerprint"]
        if fingerprint in fingerprints:
            raise ValueError(f"duplicate fingerprint: {fingerprint}")
        fingerprints.add(fingerprint)
        label = metadata["optional"]["label"]
        if label not in label_counts:
            raise ValueError(f"unknown label: {label}")
        if label == "no_loop":
            no_loop = metadata["optional"].get("no_loop_audit", {})
            if no_loop.get("positive_matches") != 0:
                raise ValueError(f"negative has a strict pose match: {directory.name}")
            if no_loop.get("decision_output_index") != EVENT_OUTPUT_INDEX:
                raise ValueError(f"negative decision index mismatch: {directory.name}")
            if (
                float(no_loop.get("nearest_history_distance_meters", -1.0))
                <= MINIMUM_CLEAR_NEGATIVE_DISTANCE_METERS
            ):
                raise ValueError(f"negative pose margin is not clear: {directory.name}")
            appearance = no_loop.get("appearance_audit", {})
            if appearance.get("overlap_matches") != 0:
                raise ValueError(f"negative has visual overlap matches: {directory.name}")
            if appearance_overlap(
                float(appearance.get("max_pair_score", 1.0)),
                float(appearance.get("run3_score", 1.0)),
                float(appearance.get("run5_score", 1.0)),
            ):
                raise ValueError(f"negative appearance margin is not clear: {directory.name}")
        label_counts[label] += 1
        files: dict[str, dict[str, Any]] = {}
        for name in ("input_video.mp4", "target_video.mp4", "prompt.txt", "metadata.json"):
            path = directory / name
            size = path.stat().st_size
            payload_bytes += size
            files[name] = {"bytes": size, "sha256": _sha256_file(path)}
        records.append(
            {
                "sample_id": directory.name,
                "label": label,
                "sequence": metadata["optional"]["sequence"],
                "source_duration_seconds": metadata["optional"][
                    "source_duration_seconds"
                ],
                "fingerprint": fingerprint,
                "files": files,
                "media": validation["media"],
            }
        )

    report = {
        "schema_version": "task184-output-audit/1",
        "status": "PASS",
        "expected_commit": args.expected_commit,
        "sample_count": len(records),
        "payload_object_count": len(records) * 4,
        "payload_bytes": payload_bytes,
        "label_counts": label_counts,
        "full_decode": args.full_decode,
        "unique_fingerprints": len(fingerprints),
        "samples": records,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    args.output_json.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
