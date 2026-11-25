#!/usr/bin/env python3
"""Completely read back and verify one formal Task 251 Validation run."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PIPELINE_ROOT.parents[2]
sys.path.insert(0, str(PIPELINE_ROOT))
sys.path.insert(0, str(REPOSITORY_ROOT))

from core.sample import probe_video  # noqa: E402
from reference.metadata_contract.core.base import validate_sample_directory  # noqa: E402
from src.config import (  # noqa: E402
    FRAME_COUNT,
    PROMPT,
    REFERENCE_PATH,
    SOURCE_PREFIX,
    TV2V_PRODUCING_COMMIT,
    TV2V_TASK_TREE,
)
from src.source import (  # noqa: E402
    list_s3_sample_ids,
    load_selection_manifest,
    parse_s3_uri,
    selected_sample_ids,
    sha256_file,
)


EXPECTED_NAMES = {
    "input_video.mp4",
    "target_video.mp4",
    "prompt.txt",
    "metadata.json",
    REFERENCE_PATH,
}


def md5_file(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def decoded_first_frame_md5(path: Path) -> str:
    output = subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-frames:v",
            "1",
            "-pix_fmt",
            "rgb24",
            "-f",
            "md5",
            "-",
        ],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if not output.startswith("MD5="):
        raise ValueError(f"unexpected ffmpeg MD5 output: {output}")
    return output.removeprefix("MD5=")


def list_current_objects(client: Any, bucket: str, prefix: str) -> list[dict[str, Any]]:
    paginator = client.get_paginator("list_objects_v2")
    objects: list[dict[str, Any]] = []
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        objects.extend(page.get("Contents", []))
    return sorted(objects, key=lambda item: item["Key"])


def version_inventory(client: Any, bucket: str, prefix: str) -> dict[str, int]:
    paginator = client.get_paginator("list_object_versions")
    version_count = latest_version_count = deletion_marker_count = 0
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix + "/"):
        versions = page.get("Versions", [])
        version_count += len(versions)
        latest_version_count += sum(bool(item["IsLatest"]) for item in versions)
        deletion_marker_count += len(page.get("DeleteMarkers", []))
    return {
        "all_version_count": version_count,
        "latest_version_count": latest_version_count,
        "deletion_marker_count": deletion_marker_count,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--download-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--producing-commit", required=True)
    parser.add_argument("--task-tree-sha256", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--generator-instance-id", required=True)
    parser.add_argument("--expected-samples", type=int)
    parser.add_argument("--selection-manifest", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--reuse-download-root", action="store_true")
    parser.add_argument("--externally-verified-version-count", type=int)
    parser.add_argument("--externally-verified-latest-version-count", type=int)
    parser.add_argument("--externally-verified-deletion-marker-count", type=int)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selection_manifest = (
        load_selection_manifest(args.selection_manifest)
        if args.selection_manifest is not None
        else None
    )
    selected_from_manifest = (
        selected_sample_ids(selection_manifest) if selection_manifest is not None else None
    )
    expected_samples = args.expected_samples
    if expected_samples is None:
        expected_samples = len(selected_from_manifest) if selected_from_manifest is not None else 100
    if expected_samples <= 0:
        raise ValueError("expected-samples must be positive")
    if selected_from_manifest is not None and expected_samples != len(selected_from_manifest):
        raise ValueError("expected-samples differs from selection manifest")
    if args.download_root.exists() and not args.reuse_download_root:
        raise FileExistsError(f"download root already exists: {args.download_root}")
    if args.output.exists():
        raise FileExistsError(f"evidence output already exists: {args.output}")
    args.download_root.mkdir(parents=True, exist_ok=args.reuse_download_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    import boto3

    client = boto3.client("s3", region_name=args.region)
    bucket, prefix = parse_s3_uri(args.prefix)
    objects = list_current_objects(client, bucket, prefix)
    if len(objects) != expected_samples * len(EXPECTED_NAMES):
        raise ValueError(f"unexpected payload object count: {len(objects)}")

    samples: dict[str, dict[str, dict[str, Any]]] = {}
    name_counts: Counter[str] = Counter()
    for item in objects:
        relative = item["Key"][len(prefix) + 1 :]
        sample_id, name = relative.split("/", 1)
        if name not in EXPECTED_NAMES:
            raise ValueError(f"unexpected object name: {name}")
        if name in samples.setdefault(sample_id, {}):
            raise ValueError(f"duplicate object: {sample_id}/{name}")
        samples[sample_id][name] = item
        name_counts[name] += 1
    if len(samples) != expected_samples:
        raise ValueError(f"unexpected sample count: {len(samples)}")
    if any(set(inventory) != EXPECTED_NAMES for inventory in samples.values()):
        raise ValueError("sample object inventory differs from canonical shape")

    source_ids = list_s3_sample_ids(client, SOURCE_PREFIX)
    selected_ids = sorted(samples)
    expected_ids = (
        selected_from_manifest
        if selected_from_manifest is not None
        else source_ids[:expected_samples]
    )
    if selected_ids != expected_ids:
        raise ValueError("Validation samples differ from the declared source selection")

    def download(item: dict[str, Any]) -> dict[str, Any]:
        relative = item["Key"][len(prefix) + 1 :]
        destination = args.download_root / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        head = client.head_object(Bucket=bucket, Key=item["Key"])
        if not destination.exists():
            client.download_file(bucket, item["Key"], str(destination))
        if destination.stat().st_size != head["ContentLength"]:
            raise ValueError(f"download size mismatch: {relative}")
        etag = head["ETag"].strip('"')
        if "-" in etag or len(etag) != 32 or md5_file(destination) != etag:
            raise ValueError(f"object ETag/MD5 mismatch: {relative}")
        if not head.get("VersionId"):
            raise ValueError(f"missing VersionId: {relative}")
        if head.get("ServerSideEncryption") != "AES256":
            raise ValueError(f"object is not SSE-S3: {relative}")
        return {
            "relative": relative,
            "bytes": head["ContentLength"],
            "etag": etag,
            "version_id": head["VersionId"],
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        downloaded = list(executor.map(download, objects))

    canonical_valid = media_pairs_valid = reference_matches = 0
    source_identity_valid = destination_media_identity_valid = 0
    for sample_id in selected_ids:
        sample_root = args.download_root / sample_id
        validate_sample_directory(sample_root, expected_commit=args.producing_commit)
        metadata = json.loads((sample_root / "metadata.json").read_text(encoding="utf-8"))
        if (sample_root / "prompt.txt").read_text(encoding="utf-8") != PROMPT + "\n":
            raise ValueError(f"prompt drift: {sample_id}")
        if metadata["optional"]["source_tv2v"]["producing_commit"] != TV2V_PRODUCING_COMMIT:
            raise ValueError(f"upstream TV2V commit drift: {sample_id}")
        if metadata["optional"]["source_tv2v"]["task_tree"] != TV2V_TASK_TREE:
            raise ValueError(f"upstream TV2V tree drift: {sample_id}")
        if metadata["optional"]["conditioning"] != {
            "known_target_prefix_frames": 1,
            "reference_assets": [REFERENCE_PATH],
        }:
            raise ValueError(f"conditioning semantics drift: {sample_id}")
        if metadata["optional"]["evaluation"] != {
            "target_video_scored_frame_start": 1,
            "target_video_scored_frame_end_exclusive": FRAME_COUNT,
            "scored_target_frame_count": FRAME_COUNT - 1,
        }:
            raise ValueError(f"evaluation semantics drift: {sample_id}")

        input_probe = probe_video(sample_root / "input_video.mp4")
        target_probe = probe_video(sample_root / "target_video.mp4")
        expected_probe = {
            "width": 320,
            "height": 180,
            "fps": 15.0,
            "num_frames": FRAME_COUNT,
        }
        if input_probe != expected_probe or target_probe != expected_probe:
            raise ValueError(f"media contract drift: {sample_id}")
        if decoded_first_frame_md5(sample_root / "target_video.mp4") != decoded_first_frame_md5(
            sample_root / REFERENCE_PATH
        ):
            raise ValueError(f"Reference differs from target frame 0: {sample_id}")

        source_uri = metadata["source"]["uri"]
        source_bucket, _ = parse_s3_uri(source_uri)
        final_objects = metadata["optional"]["source_final_objects"]
        for name, identity in final_objects.items():
            head = client.head_object(Bucket=source_bucket, Key=identity["key"])
            observed = {
                "key": identity["key"],
                "version_id": head.get("VersionId"),
                "etag": head["ETag"].strip('"'),
                "bytes": head["ContentLength"],
            }
            if observed != identity:
                raise ValueError(f"source Final identity drift: {sample_id}/{name}")
            source_identity_valid += 1
            if name in {"input_video.mp4", "target_video.mp4"}:
                destination = samples[sample_id][name]
                if (
                    destination["Size"] != identity["bytes"]
                    or destination["ETag"].strip('"') != identity["etag"]
                ):
                    raise ValueError(f"destination media differs from source: {sample_id}/{name}")
                destination_media_identity_valid += 1

        canonical_valid += 1
        media_pairs_valid += 1
        reference_matches += 1

    external_versions = (
        args.externally_verified_version_count,
        args.externally_verified_latest_version_count,
        args.externally_verified_deletion_marker_count,
    )
    if any(value is not None for value in external_versions):
        if any(value is None for value in external_versions):
            raise ValueError("all externally verified version counts are required")
        versions = {
            "all_version_count": args.externally_verified_version_count,
            "latest_version_count": args.externally_verified_latest_version_count,
            "deletion_marker_count": args.externally_verified_deletion_marker_count,
            "verified_by": "independent-read-only-list-object-versions",
        }
    else:
        versions = {
            **version_inventory(client, bucket, prefix),
            "verified_by": "generator-instance-list-object-versions",
        }
    expected_versions = {
        "all_version_count": len(objects),
        "latest_version_count": len(objects),
        "deletion_marker_count": 0,
    }
    if {key: versions[key] for key in expected_versions} != expected_versions:
        raise ValueError(f"unexpected version inventory: {versions}")

    evidence = {
        "schema_version": "rv2v-task251-s3-readback/3",
        "recorded_at_utc": datetime.now(timezone.utc)
        .replace(microsecond=0)
        .isoformat()
        .replace("+00:00", "Z"),
        "task": "Task_251_real_robot_cross_view_translation",
        "stage": "gate-b-validation",
        "run_id": args.run_id,
        "producing_commit": args.producing_commit,
        "relevant_task_tree_sha256": args.task_tree_sha256,
        "upstream_tv2v_producing_commit": TV2V_PRODUCING_COMMIT,
        "upstream_tv2v_task_tree": TV2V_TASK_TREE,
        "s3_prefix": args.prefix.rstrip("/") + "/",
        "generator_instance_id": args.generator_instance_id,
        "source_sample_count": len(source_ids),
        "selected_sample_count": len(selected_ids),
        "selected_sample_ids": selected_ids,
        "selection": (
            {
                "mode": "sealed-manifest",
                "manifest": str(args.selection_manifest),
                "manifest_sha256": sha256_file(args.selection_manifest),
                "policy": selection_manifest["selection_policy"],
            }
            if selection_manifest is not None
            else {
                "mode": "contiguous-source-order",
                "offset": 0,
                "limit": expected_samples,
            }
        ),
        "canonical_samples_valid": canonical_valid,
        "media_pairs_valid": media_pairs_valid,
        "reference_frame_zero_matches": reference_matches,
        "source_final_identities_valid": source_identity_valid,
        "destination_media_source_identities_valid": destination_media_identity_valid,
        "payload_object_count": len(objects),
        "core_object_count": len(selected_ids) * 4,
        "reference_object_count": len(selected_ids),
        "total_payload_bytes": sum(item["bytes"] for item in downloaded),
        "version_ids_present": len(downloaded),
        "sse_s3_objects": len(downloaded),
        "etag_md5_verified": len(downloaded),
        "version_inventory": versions,
        "object_name_counts": dict(sorted(name_counts.items())),
        "objects": sorted(downloaded, key=lambda item: item["relative"]),
        "media_contract": {
            "width": 320,
            "height": 180,
            "fps": 15.0,
            "input_frames": FRAME_COUNT,
            "target_frames": FRAME_COUNT,
            "scored_target_frame_start": 1,
            "scored_target_frames": FRAME_COUNT - 1,
            "reference_path": REFERENCE_PATH,
            "reference_mime_type": "image/png",
        },
        "verification": "complete-s3-readback",
        "human_attestation": "pending",
    }
    args.output.write_text(
        json.dumps(evidence, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(evidence, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
