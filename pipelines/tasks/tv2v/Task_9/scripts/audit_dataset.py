#!/usr/bin/env python3
"""Audit one immutable Task 9 v5 Validation or Final S3 prefix."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse

import boto3
from botocore.config import Config

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.base import PUBLISH_FILES, validate_metadata
from src.pipeline import config as defaults
from src.pipeline.pipeline import validate_task_sample


def parse_s3(uri: str) -> tuple[str, str]:
    parsed = urlparse(uri)
    if parsed.scheme != "s3" or not parsed.netloc or not parsed.path.strip("/"):
        raise ValueError(f"Invalid S3 URI: {uri}")
    return parsed.netloc, parsed.path.strip("/")


def list_objects(client, bucket: str, prefix: str) -> list[dict]:
    result = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix=prefix.rstrip("/") + "/"):
        result.extend(page.get("Contents", []))
    return result


def read_object(
    client, bucket: str, key: str, *, retain_payload: bool = False
) -> tuple[bytes | None, dict]:
    response = client.get_object(Bucket=bucket, Key=key)
    body = response["Body"]
    digest = hashlib.sha256()
    pieces = [] if retain_payload else None
    total = 0
    for block in iter(lambda: body.read(1 << 20), b""):
        digest.update(block)
        if pieces is not None:
            pieces.append(block)
        total += len(block)
    payload = b"".join(pieces) if pieces is not None else None
    if total != int(response["ContentLength"]):
        raise ValueError(f"Short S3 readback: s3://{bucket}/{key}")
    version_id = response.get("VersionId")
    if not isinstance(version_id, str) or not version_id:
        raise ValueError(f"S3 object lacks VersionId: s3://{bucket}/{key}")
    return payload, {
        "key": key,
        "bytes": total,
        "sha256": digest.hexdigest(),
        "version_id": version_id,
        "etag": str(response.get("ETag", "")).strip('"'),
    }


def write_json(path: Path, value: dict) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sample_index_list(value: str) -> tuple[int, ...]:
    try:
        result = tuple(
            sorted({int(item.strip()) for item in value.split(",") if item.strip()})
        )
    except ValueError as error:
        raise argparse.ArgumentTypeError("sample indices must be integers") from error
    if not result or result[0] < 0 or result[-1] >= defaults.EXPECTED_TOTAL:
        raise argparse.ArgumentTypeError("sample indices are outside Task 9 v5")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile")
    parser.add_argument("--region", default=defaults.REGION)
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--expected-commit", required=True)
    parser.add_argument("--expected-count", type=int, required=True)
    parser.add_argument("--sample-indices", type=sample_index_list)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--decode-all", action="store_true")
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.expected_count < 1:
        parser.error("--expected-count must be at least 1")
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.sample_indices is not None and len(args.sample_indices) != args.expected_count:
        parser.error("--expected-count must equal the number of --sample-indices")

    session = boto3.Session(profile_name=args.profile, region_name=args.region)
    client = session.client(
        "s3",
        region_name=args.region,
        config=Config(
            max_pool_connections=max(16, args.workers * 2),
            connect_timeout=30,
            read_timeout=300,
            retries={"max_attempts": 10, "mode": "adaptive"},
        ),
    )
    bucket, prefix = parse_s3(args.s3_prefix)
    if client.get_bucket_versioning(Bucket=bucket).get("Status") != "Enabled":
        raise RuntimeError(f"Bucket versioning is not enabled: {bucket}")

    listed = list_objects(client, bucket, prefix)
    by_sample: dict[str, dict[str, dict]] = defaultdict(dict)
    unexpected = []
    for item in listed:
        relative = item["Key"].removeprefix(prefix.rstrip("/") + "/")
        parts = relative.split("/")
        if len(parts) != 2 or parts[1] not in PUBLISH_FILES:
            unexpected.append(item["Key"])
            continue
        sample_id, filename = parts
        if filename in by_sample[sample_id]:
            raise RuntimeError(f"Duplicate live key: {item['Key']}")
        by_sample[sample_id][filename] = item

    expected_indices = (
        args.sample_indices
        if args.sample_indices is not None
        else tuple(range(args.expected_count))
    )
    expected_ids = {
        f"{defaults.TASK_SLUG}_{index:09d}" for index in expected_indices
    }
    missing_ids = sorted(expected_ids - set(by_sample))
    extra_ids = sorted(set(by_sample) - expected_ids)
    incomplete = {
        sample_id: sorted(set(PUBLISH_FILES) - set(files))
        for sample_id, files in by_sample.items()
        if set(files) != set(PUBLISH_FILES)
    }
    if unexpected or missing_ids or extra_ids or incomplete:
        raise RuntimeError(
            "S3 inventory invalid: "
            f"unexpected={unexpected[:5]} missing={missing_ids[:5]} "
            f"extra={extra_ids[:5]} incomplete={dict(list(incomplete.items())[:5])}"
        )

    def inspect_sample(sample_id: str) -> dict:
        base = f"{prefix.rstrip('/')}/{sample_id}"
        payloads = {}
        objects = []
        for filename in PUBLISH_FILES:
            retain_payload = filename in {"metadata.json", "prompt.txt"}
            payload, identity = read_object(
                client,
                bucket,
                f"{base}/{filename}",
                retain_payload=retain_payload,
            )
            if payload is not None:
                payloads[filename] = payload
            objects.append(identity)
        metadata = json.loads(payloads["metadata.json"].decode("utf-8"))
        validate_metadata(
            metadata,
            sample_id,
            expected_commit=args.expected_commit,
            require_1_2=True,
        )
        prompt = payloads["prompt.txt"].decode("utf-8").strip()
        dataset = metadata["source"]["dataset"]
        split = metadata["source"]["split"]
        degradation = metadata["optional"].get("degradation")
        if dataset == defaults.REDS_DATASET:
            expected_prompt = defaults.PROMPT_REDS
            expected_frames = defaults.WINDOW_FRAMES
            expected_degradation = "motion_blur"
            if split not in {"validation", "train"}:
                raise ValueError(f"Invalid REDS split for {sample_id}")
        elif dataset == defaults.VIMEO_DATASET:
            expected_prompt = defaults.PROMPT_VIMEO
            expected_frames = defaults.VIMEO_NATIVE_FRAMES
            expected_degradation = "additive_noise"
            if split != "test":
                raise ValueError(f"Invalid Vimeo-90K split for {sample_id}")
        else:
            raise ValueError(f"Unrecognized Task 9 source for {sample_id}")
        if prompt != expected_prompt:
            raise ValueError(f"Prompt mismatch for {sample_id}")
        if degradation != expected_degradation:
            raise ValueError(f"Degradation mismatch for {sample_id}")
        if metadata["pipeline"]["version"] != defaults.PIPELINE_VERSION:
            raise ValueError(f"Pipeline version mismatch for {sample_id}")
        pairing = metadata["optional"].get("pairing", {})
        if metadata["media"]["input"]["num_frames"] != expected_frames:
            raise ValueError(f"Frame-count mismatch for {sample_id}")
        if metadata["media"]["target"]["num_frames"] != expected_frames:
            raise ValueError(f"Target frame-count mismatch for {sample_id}")
        if pairing.get("num_frames") != expected_frames:
            raise ValueError(f"Pairing frame-count mismatch for {sample_id}")
        return {
            "sample_id": sample_id,
            "fingerprint": metadata["identity"]["sample_fingerprint"],
            "source_sample_id": metadata["source"]["sample_id"],
            "dataset": dataset,
            "split": split,
            "degradation": degradation,
            "frame_count": expected_frames,
            "source_ordinal": pairing["source_ordinal"],
            "window_ordinal": pairing["window_ordinal"],
            "objects": sorted(objects, key=lambda item: item["key"]),
        }

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        inspected = list(executor.map(inspect_sample, sorted(by_sample)))

    fingerprints = [item["fingerprint"] for item in inspected]
    sources = [item["source_sample_id"] for item in inspected]
    if len(fingerprints) != len(set(fingerprints)):
        raise RuntimeError("Duplicate sample fingerprint in audited prefix")
    if len(sources) != len(set(sources)):
        raise RuntimeError("Duplicate source window in audited prefix")

    decoded_ids = []
    if args.decode_all:
        with tempfile.TemporaryDirectory(prefix="task9-v5-audit-") as temporary_name:
            temporary = Path(temporary_name)

            def download_and_validate(sample_id: str) -> str:
                sample_dir = temporary / sample_id
                sample_dir.mkdir()
                try:
                    for filename in PUBLISH_FILES:
                        client.download_file(
                            bucket,
                            f"{prefix.rstrip('/')}/{sample_id}/{filename}",
                            str(sample_dir / filename),
                        )
                    validate_task_sample(sample_dir)
                    return sample_id
                finally:
                    shutil.rmtree(sample_dir, ignore_errors=True)

            with ThreadPoolExecutor(max_workers=min(args.workers, 12)) as executor:
                decoded_ids = list(executor.map(download_and_validate, sorted(by_sample)))

    object_entries = sorted(
        [entry for item in inspected for entry in item["objects"]],
        key=lambda item: item["key"],
    )
    inventory = {
        "schema_version": "task9-v5-s3-inventory/1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "s3_prefix": args.s3_prefix.rstrip("/") + "/",
        "bucket_versioning": "Enabled",
        "expected_commit": args.expected_commit,
        "sample_count": len(inspected),
        "payload_object_count": len(object_entries),
        "payload_bytes": sum(item["bytes"] for item in object_entries),
        "objects": object_entries,
    }
    inventory_sha256 = write_json(args.inventory, inventory)
    dataset_counts = Counter(item["dataset"] for item in inspected)
    split_counts = Counter(item["split"] for item in inspected)
    degradation_counts = Counter(item["degradation"] for item in inspected)
    frame_counts = Counter(item["frame_count"] for item in inspected)
    window_counts = Counter(item["window_ordinal"] for item in inspected)
    report = {
        "schema_version": "task9-v5-dataset-audit/1",
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "valid": True,
        "s3_prefix": args.s3_prefix.rstrip("/") + "/",
        "expected_commit": args.expected_commit,
        "pipeline_version": defaults.PIPELINE_VERSION,
        "sample_count": len(inspected),
        "payload_object_count": len(object_entries),
        "payload_bytes": inventory["payload_bytes"],
        "metadata_1_2_count": len(inspected),
        "unique_fingerprint_count": len(set(fingerprints)),
        "unique_source_window_count": len(set(sources)),
        "dataset_counts": dict(sorted(dataset_counts.items())),
        "split_counts": dict(sorted(split_counts.items())),
        "degradation_counts": dict(sorted(degradation_counts.items())),
        "frame_count_distribution": {
            str(key): value for key, value in sorted(frame_counts.items())
        },
        "window_ordinal_counts": {
            str(key): value for key, value in sorted(window_counts.items())
        },
        "complete_readback_sha256_count": len(object_entries),
        "version_id_count": len(object_entries),
        "decoded_task_validation_count": len(decoded_ids),
        "decoded_task_validation_samples": decoded_ids,
        "inventory_file": str(args.inventory),
        "inventory_sha256": inventory_sha256,
    }
    report_sha256 = write_json(args.report, report)
    print(
        json.dumps(
            {
                "status": "PASS",
                "inventory": str(args.inventory),
                "inventory_sha256": inventory_sha256,
                "report": str(args.report),
                "report_sha256": report_sha256,
                "sample_count": len(inspected),
                "payload_object_count": len(object_entries),
                "payload_bytes": inventory["payload_bytes"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
