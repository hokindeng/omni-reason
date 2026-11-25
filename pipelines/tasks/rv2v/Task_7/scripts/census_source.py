#!/usr/bin/env python3
"""Build the exact-version Task 7 ZIP-member and candidate census."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import zipfile
from pathlib import Path

import boto3
from botocore.config import Config

TASK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TASK_ROOT))

from src.census import (  # noqa: E402
    analyze_members,
    canonical_json_bytes,
    current_style_archives,
    digest,
)
from src.config import RAW_BUCKET, RAW_PREFIX  # noqa: E402
from src.remote_zip import S3RangeReader  # noqa: E402


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(canonical_json_bytes(value))
    temporary.replace(path)


def list_version_pages(client: object) -> list[dict[str, object]]:
    paginator = client.get_paginator("list_object_versions")
    return list(paginator.paginate(Bucket=RAW_BUCKET, Prefix=RAW_PREFIX))


def scan_archive(archive: dict[str, object], checkpoint_dir: Path) -> dict[str, object]:
    checkpoint = checkpoint_dir / f"{int(archive['shard']):03d}.json"
    if checkpoint.exists():
        cached = json.loads(checkpoint.read_text(encoding="utf-8"))
        if cached.get("archive") != archive:
            raise ValueError(f"stale checkpoint identity: {checkpoint}")
        return cached
    client = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
    )
    reader = S3RangeReader(
        client,
        bucket=RAW_BUCKET,
        key=str(archive["key"]),
        version_id=str(archive["version_id"]),
        size=int(archive["bytes"]),
    )
    with zipfile.ZipFile(reader) as handle:
        result = analyze_members(handle.infolist(), archive)
        # ``ZipFile.testzip`` would stream every multi-GB media member, so CRC
        # verification is deliberately deferred to the complete media census.
    atomic_json(checkpoint, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--candidates-output", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        raise SystemExit("--workers must be in [1, 16]")

    client = boto3.client(
        "s3",
        region_name="us-east-2",
        config=Config(retries={"max_attempts": 8, "mode": "adaptive"}),
    )
    archives = current_style_archives(list_version_pages(client))
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, object]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        pending = {
            executor.submit(scan_archive, archive, args.checkpoint_dir): archive
            for archive in archives
        }
        for future in concurrent.futures.as_completed(pending):
            archive = pending[future]
            row = future.result()
            rows.append(row)
            print(
                f"shard={archive['shard']} samples={row['sample_count']} "
                f"references={row['reference_count']}",
                flush=True,
            )
    rows.sort(key=lambda row: int(row["archive"]["shard"]))
    candidates = [
        candidate
        for row in rows
        for candidate in row.pop("candidates")
    ]
    candidates.sort(key=lambda row: (int(row["shard"]), row["source_sample_id"]))
    inventory_identity = [
        {
            key: archive[key]
            for key in ("shard", "key", "version_id", "etag", "bytes")
        }
        for archive in archives
    ]
    candidate_identity = [
        {
            "source_sample_id": row["source_sample_id"],
            "shard": row["shard"],
            "archive_version_id": row["archive"]["version_id"],
            "members": row["members"],
        }
        for row in candidates
    ]
    candidate_manifest = {
        "schema_version": "task7-refvideo6m-style-candidates/1",
        "source_inventory_sha256": digest(inventory_identity),
        "candidate_count": len(candidates),
        "candidate_identity_sha256": digest(candidate_identity),
        "prompt_validation": "NOT_MEASURED",
        "candidates": candidates,
    }
    report = {
        "schema_version": "task7-refvideo6m-style-census/1",
        "source": {
            "bucket": RAW_BUCKET,
            "prefix": RAW_PREFIX,
            "archive_count": len(archives),
            "inventory_sha256": candidate_manifest["source_inventory_sha256"],
            "objects": inventory_identity,
        },
        "scope": {
            "shards": "167..500 inclusive",
            "mixed_boundary_shards_excluded": [166, 501],
            "zip_member_index": "complete",
            "prompt_json": "NOT_MEASURED",
            "media_decode": "NOT_MEASURED",
        },
        "totals": {
            "samples": sum(int(row["sample_count"]) for row in rows),
            "prompts": sum(int(row["prompt_count"]) for row in rows),
            "inputs": sum(int(row["input_count"]) for row in rows),
            "targets": sum(int(row["target_count"]) for row in rows),
            "references": sum(int(row["reference_count"]) for row in rows),
            "eligible_member_sets": len(candidates),
            "incomplete": sum(len(row["incomplete"]) for row in rows),
            "unknown_members": sum(len(row["unknown_members"]) for row in rows),
            "empty_members": sum(len(row["empty_members"]) for row in rows),
        },
        "candidate_identity_sha256": candidate_manifest["candidate_identity_sha256"],
        "archives": rows,
    }
    atomic_json(args.candidates_output, candidate_manifest)
    atomic_json(args.output, report)
    print(
        f"PASS archives={len(archives)} candidates={len(candidates)} "
        f"inventory_sha256={report['source']['inventory_sha256']}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
