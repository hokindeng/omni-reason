#!/usr/bin/env python3
"""Freeze Task 275's 627 exact annotation/data source pairs from Raw S3."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import config  # noqa: E402


def _sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _identity(s3, path: str, expected: dict) -> dict:
    prefix = config.RAW_PREFIX.removeprefix("s3://__OMNI_TV2V_BUCKET__/")
    key = prefix + "payloads/" + path
    head = s3.head_object(Bucket="__OMNI_TV2V_BUCKET__", Key=key)
    metadata = head.get("Metadata", {})
    if (
        head["ContentLength"] != expected["size"]
        or metadata.get("source_sha256") != expected["sha256"]
        or metadata.get("source_revision") != config.SOURCE_REVISION
        or not head.get("VersionId")
    ):
        raise ValueError(f"Raw object identity drift: s3://__OMNI_TV2V_BUCKET__/{key}")
    return {
        "key": key,
        "version_id": head["VersionId"],
        "bytes": expected["size"],
        "sha256": expected["sha256"],
    }


def freeze(output: Path) -> dict:
    import boto3

    s3 = boto3.client("s3", region_name="us-east-2")
    manifest_response = s3.get_object(
        Bucket="__OMNI_TV2V_BUCKET__",
        Key=config.UPSTREAM_MANIFEST_KEY,
        VersionId=config.UPSTREAM_MANIFEST_VERSION_ID,
    )
    manifest_bytes = manifest_response["Body"].read()
    if (
        len(manifest_bytes) != config.UPSTREAM_MANIFEST_BYTES
        or _sha256(manifest_bytes) != config.UPSTREAM_MANIFEST_SHA256
    ):
        raise ValueError("bound Task 275 upstream manifest identity drift")
    records = [
        json.loads(line)
        for line in manifest_bytes.decode("utf-8").splitlines()
        if line
    ]
    by_path = {item["path"]: item for item in records}
    if len(records) != 1260 or len(by_path) != len(records):
        raise ValueError("Task 275 upstream manifest must contain 1,260 unique paths")
    annotation_sequences = {
        Path(path).stem
        for path in by_path
        if path.startswith("anno_preview/") and path.endswith(".pkl")
    }
    data_sequences = {
        Path(path).stem
        for path in by_path
        if path.startswith("data/") and path.endswith(".tar")
    }
    if annotation_sequences != data_sequences or len(annotation_sequences) != 627:
        raise ValueError("Task 275 annotation/data source pairing drift")

    gate_sequences = [item["sequence"] for item in config.GATE_B_SELECTIONS]
    if len(gate_sequences) != len(set(gate_sequences)):
        raise ValueError("Task 275 Gate B risk sequences are not distinct")
    if not set(gate_sequences).issubset(annotation_sequences):
        raise ValueError("Task 275 Gate B risk sequence is absent from Raw")
    ordered = gate_sequences + sorted(annotation_sequences - set(gate_sequences))

    def verify_pair(sequence: str) -> tuple[dict, dict]:
        annotation_path = f"anno_preview/{sequence}.pkl"
        data_path = f"data/{sequence}.tar"
        return (
            _identity(s3, annotation_path, by_path[annotation_path]),
            _identity(s3, data_path, by_path[data_path]),
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=32) as executor:
        pairs = dict(zip(ordered, executor.map(verify_pair, ordered)))

    candidates = []
    for ordinal, sequence in enumerate(ordered, 1):
        annotation, data = pairs[sequence]
        candidates.append(
            {
                "ordinal": ordinal,
                "sequence": sequence,
                "annotation": annotation,
                "data": data,
            }
        )
        if ordinal % 50 == 0:
            print(f"verified {ordinal}/627 source pairs", flush=True)
    result = {
        "schema": "task275-source-inventory/v3",
        "source_dataset": config.SOURCE_DATASET,
        "source_revision": config.SOURCE_REVISION,
        "upstream_manifest": {
            "key": config.UPSTREAM_MANIFEST_KEY,
            "version_id": config.UPSTREAM_MANIFEST_VERSION_ID,
            "bytes": config.UPSTREAM_MANIFEST_BYTES,
            "sha256": config.UPSTREAM_MANIFEST_SHA256,
        },
        "candidate_count": len(candidates),
        "candidates": candidates,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=config.SOURCE_INVENTORY_FILE)
    args = parser.parse_args()
    result = freeze(args.output)
    print(json.dumps({"candidate_count": result["candidate_count"]}))


if __name__ == "__main__":
    main()
