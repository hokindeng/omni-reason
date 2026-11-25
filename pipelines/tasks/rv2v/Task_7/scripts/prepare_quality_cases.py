#!/usr/bin/env python3
"""Select and locally extract deterministic source-native quality cases."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.census import canonical_json_bytes, validate_candidate_prompt  # noqa: E402
from src.config import RAW_BUCKET  # noqa: E402
from src.remote_zip import S3RangeReader  # noqa: E402


def payload_bytes(candidate: dict[str, object]) -> int:
    return sum(int(member["bytes"]) for member in candidate["members"].values())


def select(candidates: list[dict[str, object]]) -> list[dict[str, object]]:
    ranked = sorted(candidates, key=lambda row: (payload_bytes(row), row["source_sample_id"]))
    count = len(ranked)
    choices = [
        ("shortest_bytes", ranked[0]),
        ("median_bytes", ranked[math.ceil(0.50 * count) - 1]),
        ("p95_bytes", ranked[math.ceil(0.95 * count) - 1]),
        ("p99_bytes", ranked[math.ceil(0.99 * count) - 1]),
        ("largest_bytes", ranked[-1]),
        (
            "largest_reference",
            max(
                candidates,
                key=lambda row: (
                    int(row["members"]["reference"]["bytes"]),
                    row["source_sample_id"],
                ),
            ),
        ),
        ("first_canonical", candidates[0]),
        ("last_canonical", candidates[-1]),
    ]
    selected: dict[str, dict[str, object]] = {}
    for role, candidate in choices:
        source_id = str(candidate["source_sample_id"])
        if source_id not in selected:
            selected[source_id] = {
                "source_sample_id": source_id,
                "roles": [],
                "candidate": candidate,
            }
        selected[source_id]["roles"].append(role)
    if len(selected) < 6:
        raise ValueError("quality selection collapsed below six unique cases")
    return sorted(selected.values(), key=lambda row: row["source_sample_id"])


def extract_case(client: object, row: dict[str, object], output_root: Path) -> None:
    candidate = row["candidate"]
    archive = candidate["archive"]
    reader = S3RangeReader(
        client,
        bucket=RAW_BUCKET,
        key=archive["key"],
        version_id=archive["version_id"],
        size=int(archive["bytes"]),
    )
    destination = output_root / row["source_sample_id"]
    destination.mkdir(parents=True, exist_ok=True)
    filenames = {
        "prompt": "prompt.json",
        "input": "input_video.mp4",
        "target": "target_video.mp4",
        "reference": "reference_image1.jpeg",
    }
    with zipfile.ZipFile(reader) as handle:
        payloads = {
            kind: handle.read(candidate["members"][kind]["path"])
            for kind in filenames
        }
    validate_candidate_prompt(candidate, payloads["prompt"])
    for kind, filename in filenames.items():
        path = destination / filename
        expected = payloads[kind]
        if path.exists():
            if path.read_bytes() != expected:
                raise ValueError(f"divergent existing quality file: {path}")
            continue
        path.write_bytes(expected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, required=True)
    parser.add_argument("--selection-output", type=Path, required=True)
    parser.add_argument("--local-output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.candidates.read_text(encoding="utf-8"))
    candidates = manifest["candidates"]
    selected = select(candidates)
    client = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
    )
    for row in selected:
        extract_case(client, row, args.local_output)
        print(f"extracted {row['source_sample_id']} roles={','.join(row['roles'])}")
    selection = {
        "schema_version": "task7-refvideo6m-quality-selection/1",
        "candidate_identity_sha256": manifest["candidate_identity_sha256"],
        "selection_policy": (
            "nearest-rank payload-byte minimum, median, p95, p99, maximum; "
            "maximum Reference bytes; first and last canonical candidates"
        ),
        "case_count": len(selected),
        "cases": [
            {
                "source_sample_id": row["source_sample_id"],
                "roles": row["roles"],
                "shard": row["candidate"]["shard"],
                "source_payload_bytes": payload_bytes(row["candidate"]),
                "reference_bytes": row["candidate"]["members"]["reference"]["bytes"],
                "archive": row["candidate"]["archive"],
            }
            for row in selected
        ],
    }
    args.selection_output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.selection_output.with_suffix(args.selection_output.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(selection))
    temporary.replace(args.selection_output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
