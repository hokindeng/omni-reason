#!/usr/bin/env python3
"""Build the complete deterministic Task 24 Full manifest from frozen Raw."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.config import (  # noqa: E402
    EXPECTED_FULL_UNITS,
    FULL_SELECTION_SCHEMA,
    RAW_PREFIX,
    SOURCE_INVENTORY_SHA256,
    SOURCE_REPOSITORY_COUNT,
    TASK_NAME,
)
from src.source import (  # noqa: E402
    _digest_sample,
    canonical_sample_id,
    download_raw_provenance,
    frozen_maps,
    load_jsonl,
    parse_s3_uri,
    sha256_file,
    validate_full_manifest,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-prefix", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summary-output", type=Path)
    parser.add_argument("--aws-profile")
    parser.add_argument("--region", default="us-east-2")
    return parser.parse_args()


def _current_identity(client: Any, row: dict[str, Any], receipt: dict[str, Any]) -> None:
    head = client.head_object(
        Bucket=receipt["s3_bucket"],
        Key=receipt["s3_key"],
        ChecksumMode="ENABLED",
    )
    expected = {
        "version_id": receipt["version_id"],
        "etag": receipt["etag"],
        "checksum_sha256": receipt["checksum_sha256"],
        "bytes": row["size"],
        "sha256": receipt["sha256"],
        "server_side_encryption": "AES256",
    }
    observed = {
        "version_id": head.get("VersionId"),
        "etag": head.get("ETag"),
        "checksum_sha256": head.get("ChecksumSHA256"),
        "bytes": head["ContentLength"],
        "sha256": head.get("Metadata", {}).get("sha256"),
        "server_side_encryption": head.get("ServerSideEncryption"),
    }
    if observed != expected:
        raise RuntimeError(f"frozen Raw object identity changed: {row['s3_key']}")


def _read_raw_jsonl(
    client: Any,
    row: dict[str, Any],
    receipt: dict[str, Any],
    destination: Path,
) -> list[dict[str, Any]]:
    _current_identity(client, row, receipt)
    client.download_file(
        receipt["s3_bucket"],
        receipt["s3_key"],
        str(destination),
        ExtraArgs={"ChecksumMode": "ENABLED"},
    )
    if destination.stat().st_size != row["size"] or sha256_file(destination) != receipt["sha256"]:
        raise RuntimeError(f"downloaded frozen Raw object differs: {row['s3_key']}")
    return load_jsonl(destination)


def _media_record(row: dict[str, Any]) -> dict[str, Any]:
    if row.get("lfs_size") != row["size"] or row.get("lfs_oid") is None:
        raise RuntimeError(f"media is not a resolved LFS object: {row['s3_key']}")
    return {"path": row["path"], "bytes": row["size"], "sha256": row["lfs_oid"]}


def build_manifest(client: Any, raw_prefix: str, provenance_root: Path) -> dict[str, Any]:
    provenance = download_raw_provenance(client, raw_prefix, provenance_root)
    repositories = load_jsonl(provenance["source-repositories.jsonl"])
    if len(repositories) != SOURCE_REPOSITORY_COUNT:
        raise RuntimeError("frozen source repository count differs")
    inventory, receipts = frozen_maps(
        provenance["source-inventory.jsonl"],
        provenance["mirror-receipts.jsonl"],
    )
    _, normalized_prefix = parse_s3_uri(raw_prefix)
    if normalized_prefix != RAW_PREFIX:
        raise ValueError("raw prefix differs from frozen Task 24 identity")

    samples: list[dict[str, Any]] = []
    for repo in sorted(repositories, key=lambda item: item["repo_id"]):
        repo_id = repo["repo_id"]
        revision = repo["revision"]
        if repo.get("private") or repo.get("gated"):
            raise RuntimeError(f"frozen repository is not public: {repo_id}")
        episode_key = f"{RAW_PREFIX}/upstream/{repo_id}/meta/episodes.jsonl"
        episode_row = inventory.get(episode_key)
        episode_receipt = receipts.get(episode_key)
        if episode_row is None or episode_receipt is None:
            raise RuntimeError(f"episode metadata is absent: {repo_id}")
        episodes = _read_raw_jsonl(
            client,
            episode_row,
            episode_receipt,
            provenance_root / f"episodes-{_digest_sample(repo_id, revision, 0)}.jsonl",
        )
        episode_indices = [item.get("episode_index") for item in episodes]
        if (
            episode_indices != sorted(episode_indices)
            or len(episode_indices) != len(set(episode_indices))
        ):
            raise RuntimeError(f"episode metadata order or uniqueness differs: {repo_id}")
        action = repo_id.removeprefix("RoboCOIN/Airbot_MMK2_")
        for episode in episodes:
            episode_index = episode["episode_index"]
            episode_length = episode.get("length")
            if not isinstance(episode_length, int) or episode_length < 2:
                raise RuntimeError(f"episode length is invalid: {repo_id}:{episode_index}")
            suffix = f"episode_{episode_index:06d}.mp4"
            paths = {
                "input": f"videos/chunk-{episode_index // 1000:03d}/observation.images.cam_front_rgb/{suffix}",
                "target": f"videos/chunk-{episode_index // 1000:03d}/observation.images.cam_head_rgb/{suffix}",
            }
            rows: dict[str, dict[str, Any]] = {}
            for role, path in paths.items():
                key = f"{RAW_PREFIX}/upstream/{repo_id}/{path}"
                row = inventory.get(key)
                receipt = receipts.get(key)
                if row is None or receipt is None:
                    raise RuntimeError(f"synchronized media is absent: {key}")
                if row.get("repo_id") != repo_id or row.get("revision") != revision:
                    raise RuntimeError(f"media repository identity differs: {key}")
                if receipt.get("sha256") != row.get("lfs_oid"):
                    raise RuntimeError(f"media Raw receipt differs: {key}")
                rows[role] = row
            canonical_index = len(samples)
            sample_id = canonical_sample_id(canonical_index)
            samples.append(
                {
                    "sample_id": sample_id,
                    "canonical_index": canonical_index,
                    "repo_id": repo_id,
                    "revision": revision,
                    "episode_index": episode_index,
                    "episode_length": episode_length,
                    "strata": [f"source-action/{action}"],
                    "selection_reason": "complete frozen eligible corpus in deterministic source order",
                    "input": _media_record(rows["input"]),
                    "target": _media_record(rows["target"]),
                }
            )
    manifest = {
        "schema_version": FULL_SELECTION_SCHEMA,
        "task": f"Task_24_{TASK_NAME}",
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "source_full_unit_count": EXPECTED_FULL_UNITS,
        "full_sample_count": len(samples),
        "selection_policy": (
            "complete enumeration of every frozen episode with synchronized cam_front_rgb and "
            "cam_head_rgb media; canonical indices follow repo_id then episode_index order"
        ),
        "samples": samples,
    }
    return validate_full_manifest(manifest)


def main() -> int:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.summary_output and args.summary_output.exists():
        raise FileExistsError(args.summary_output)
    import boto3

    session = boto3.Session(profile_name=args.aws_profile, region_name=args.region)
    client = session.client("s3")
    with tempfile.TemporaryDirectory(prefix="rv2v-task24-full-manifest-") as temporary:
        manifest = build_manifest(client, args.raw_prefix, Path(temporary) / "provenance")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = {
        "schema_version": "rv2v-task24-full-selection-summary/1",
        "task": manifest["task"],
        "source_inventory_sha256": SOURCE_INVENTORY_SHA256,
        "manifest_sha256": sha256_file(args.output),
        "sample_count": len(manifest["samples"]),
        "input_source_bytes": sum(item["input"]["bytes"] for item in manifest["samples"]),
        "target_source_bytes": sum(item["target"]["bytes"] for item in manifest["samples"]),
        "source_action_count": len({item["strata"][0] for item in manifest["samples"]}),
        "first_sample_id": manifest["samples"][0]["sample_id"],
        "last_sample_id": manifest["samples"][-1]["sample_id"],
    }
    if args.summary_output:
        args.summary_output.parent.mkdir(parents=True, exist_ok=True)
        args.summary_output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
