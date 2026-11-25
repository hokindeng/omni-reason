#!/usr/bin/env python3
"""Audit the exact 200,916-row Full eligibility receipt before Final generation."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import tempfile


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import (  # noqa: E402
    EXPECTED_METADATA_ROWS,
    EXPECTED_METADATA_SHA256,
    OWNER_TAG_VALUE,
    TASK_ID,
)
from src.pipeline.inventory import load_inventory  # noqa: E402
from src.pipeline.s3_source import make_s3_client, sha256_file  # noqa: E402


def download_exact(client, record: dict, destination: Path) -> None:
    request = {
        "Bucket": record["bucket"],
        "Key": record["key"],
        "VersionId": record["version_id"],
    }
    head = client.head_object(**request)
    tags = client.get_object_tagging(**request)
    tag_map = {item["Key"]: item["Value"] for item in tags["TagSet"]}
    if (
        int(head["ContentLength"]) != int(record["size"])
        or head.get("ServerSideEncryption") != "AES256"
        or head.get("Metadata", {}).get("sha256") != record["sha256"]
        or tag_map.get("Owner") != OWNER_TAG_VALUE
        or tag_map.get("Task") != TASK_ID
    ):
        raise ValueError(f"Task 402 exact Raw receipt identity differs: {record['key']}")
    response = client.get_object(**request)
    body = response["Body"]
    digest = hashlib.sha256()
    observed = 0
    try:
        with destination.open("xb") as output:
            while chunk := body.read(8 * 1024 * 1024):
                output.write(chunk)
                digest.update(chunk)
                observed += len(chunk)
    finally:
        body.close()
    if observed != int(record["size"]) or digest.hexdigest() != record["sha256"]:
        raise ValueError(f"Task 402 exact Raw receipt body differs: {record['key']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite inventory audit: {args.output}")
    inventory = load_inventory(args.inventory.resolve())
    if inventory["scope"] != "full":
        raise ValueError("Task 402 Full inventory audit requires scope=full")
    samples = {int(item["candidate_index"]): item for item in inventory["samples"]}
    client = make_s3_client(profile=args.profile, region=args.region)
    with tempfile.TemporaryDirectory(prefix="task402-full-inventory-audit-") as directory:
        root = Path(directory)
        metadata_path = root / "metadata.jsonl"
        receipt_path = root / "census-status.ndjson"
        download_exact(client, inventory["metadata"]["selected_rows_s3"], metadata_path)
        download_exact(client, inventory["census"]["status_receipt_s3"], receipt_path)
        if sha256_file(metadata_path) != EXPECTED_METADATA_SHA256:
            raise ValueError("Task 402 Full metadata digest differs")
        reasons: Counter[str] = Counter()
        eligible_indices: list[int] = []
        receipt_lines = receipt_path.open("rb")
        observed = 0
        try:
            with metadata_path.open("rb") as metadata:
                for observed, raw_metadata in enumerate(metadata, 1):
                    raw_receipt = receipt_lines.readline()
                    if not raw_receipt:
                        raise ValueError("Task 402 census receipt ended early")
                    receipt = json.loads(raw_receipt)
                    candidate_index = observed - 1
                    line_body = raw_metadata.rstrip(b"\r\n")
                    line_sha = hashlib.sha256(line_body).hexdigest()
                    if (
                        receipt.get("candidate_index") != candidate_index
                        or receipt.get("metadata_line_number") != observed
                        or receipt.get("metadata_line_sha256") != line_sha
                    ):
                        raise ValueError(f"Task 402 census row binding differs at {observed}")
                    row = json.loads(line_body)
                    if (
                        receipt.get("source_video_path") != row["source_video_path"]
                        or receipt.get("edited_video_path") != row["edited_video_path"]
                    ):
                        raise ValueError(f"Task 402 census media paths differ at {observed}")
                    if receipt.get("status") == "eligible":
                        if receipt.get("reason") is not None or candidate_index not in samples:
                            raise ValueError(f"Task 402 eligible census row differs at {observed}")
                        sample = samples[candidate_index]
                        if (
                            sample["metadata_line_sha256"] != line_sha
                            or sample["input"]["member"]["member_id"]
                            != receipt.get("input_member_id")
                            or sample["input"]["member"]["sha256"]
                            != receipt.get("input_sha256")
                            or sample["target"]["member"]["member_id"]
                            != receipt.get("target_member_id")
                            or sample["target"]["member"]["sha256"]
                            != receipt.get("target_sha256")
                        ):
                            raise ValueError(f"Task 402 eligible member binding differs at {observed}")
                        eligible_indices.append(candidate_index)
                    elif receipt.get("status") == "rejected":
                        reason = receipt.get("reason")
                        if not isinstance(reason, str) or not reason or candidate_index in samples:
                            raise ValueError(f"Task 402 rejected census row differs at {observed}")
                        reasons[reason] += 1
                    else:
                        raise ValueError(f"Task 402 census status differs at {observed}")
            if receipt_lines.readline():
                raise ValueError("Task 402 census receipt has extra rows")
        finally:
            receipt_lines.close()
    if observed != EXPECTED_METADATA_ROWS:
        raise ValueError("Task 402 Full metadata census count differs")
    accepted_digest = hashlib.sha256(
        json.dumps(eligible_indices, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (
        set(eligible_indices) != set(samples)
        or accepted_digest != inventory["census"]["accepted_indices_sha256"]
        or dict(sorted(reasons.items())) != inventory["census"]["rejection_reason_counts"]
    ):
        raise ValueError("Task 402 Full census aggregate differs")
    result = {
        "schema_version": "task402-full-inventory-audit/1",
        "status": "PASS",
        "inventory_sha256": inventory["inventory_sha256"],
        "metadata_rows": observed,
        "eligible_rows": len(eligible_indices),
        "rejected_rows": observed - len(eligible_indices),
        "rejection_reason_counts": dict(sorted(reasons.items())),
        "accepted_indices_sha256": accepted_digest,
        "checks": {
            "exact_metadata_version_sha_readback": True,
            "exact_status_receipt_version_sha_readback": True,
            "complete_ordered_row_census": True,
            "metadata_line_sha256": True,
            "official_source_target_paths": True,
            "eligible_member_id_sha256": True,
            "declared_exclusions_accounted": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, indent=2)
        output.write("\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
