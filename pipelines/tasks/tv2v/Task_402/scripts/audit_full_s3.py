#!/usr/bin/env python3
"""Independently audit every canonical Task_402 Final object by exact VersionId."""

from __future__ import annotations

import argparse
from collections import Counter
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import sys
import tempfile


PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from core import validate_metadata  # noqa: E402
from src.pipeline import CoinVEPipeline, GenerationConfig  # noqa: E402
from src.pipeline.config import OWNER_TAG_VALUE, TASK_ID, TASK_NAME  # noqa: E402
from src.pipeline.sample_io import (  # noqa: E402
    FOUR_FILES,
    validate_sample,
    video_facts_from_record,
)


FINAL_PREFIX = f"final/taxonomy/{TASK_ID}_{TASK_NAME}/"


def full_sha(value: str) -> str:
    if re.fullmatch(r"[0-9a-f]{40}", value) is None:
        raise argparse.ArgumentTypeError("must be a full lowercase commit SHA")
    return value


def download_exact(client, record: dict, destination: Path) -> None:
    request = {
        "Bucket": "__OMNI_TV2V_BUCKET__",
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
        raise ValueError(f"Final exact-version identity differs: {record['key']}")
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
        raise ValueError(f"Final exact-version body differs: {record['key']}")


def audit_one(pipeline, candidate, records: dict[str, dict]) -> dict:
    sample_prefix = f"{FINAL_PREFIX}{candidate.sample_id}/"
    expected_keys = {sample_prefix + name for name in FOUR_FILES}
    if set(records) != expected_keys:
        raise ValueError(f"Final four-object set differs for {candidate.sample_id}")
    with tempfile.TemporaryDirectory(prefix=f"audit-{candidate.sample_id}-") as directory:
        sample = Path(directory) / candidate.sample_id
        sample.mkdir()
        for name in FOUR_FILES:
            download_exact(pipeline.s3, records[sample_prefix + name], sample / name)
        metadata = json.loads((sample / "metadata.json").read_text(encoding="utf-8"))
        validate_metadata(
            metadata,
            sample_id=candidate.sample_id,
            expected_commit=pipeline.config.expected_commit,
            require_1_2=True,
        )
        record = candidate.record
        raw_input = video_facts_from_record(record["input"]["media"])
        declared_output = metadata["optional"]["input"]["transform"]["output"]
        output_input = video_facts_from_record(declared_output)
        target = video_facts_from_record(record["target"]["media"])
        expected_metadata = pipeline._metadata(candidate, raw_input, output_input, target)
        input_facts, target_facts = validate_sample(
            sample,
            expected_prompt=candidate.prompt,
            expected_metadata=expected_metadata,
            expected_commit=pipeline.config.expected_commit,
            expected_input=declared_output,
            expected_target=record["target"]["media"],
        )
        fingerprint = metadata["identity"]["sample_fingerprint"]
        return {
            "sample_id": candidate.sample_id,
            "candidate_index": candidate.index,
            "metadata_line_number": candidate.line_number,
            "instruction_count": len(candidate.instructions),
            "sample_fingerprint": fingerprint,
            "input_sha256": input_facts.sha256,
            "target_sha256": target_facts.sha256,
            "num_frames": input_facts.num_frames,
            "timeline_sha256": input_facts.timeline_sha256,
            "payload_bytes": sum(int(item["size"]) for item in records.values()),
        }


def inventory_prefix(client) -> tuple[set[str], dict[str, list[dict]], int]:
    keys: set[str] = set()
    bytes_total = 0
    for page in client.get_paginator("list_objects_v2").paginate(
        Bucket="__OMNI_TV2V_BUCKET__", Prefix=FINAL_PREFIX
    ):
        for item in page.get("Contents", []):
            keys.add(item["Key"])
            bytes_total += int(item["Size"])
    versions: dict[str, list[dict]] = {}
    delete_markers = []
    for page in client.get_paginator("list_object_versions").paginate(
        Bucket="__OMNI_TV2V_BUCKET__", Prefix=FINAL_PREFIX
    ):
        for item in page.get("Versions", []):
            versions.setdefault(item["Key"], []).append(item)
        delete_markers.extend(page.get("DeleteMarkers", []))
    if delete_markers:
        raise ValueError("Task 402 Final contains delete markers")
    return keys, versions, bytes_total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--generation-audit", type=Path, required=True)
    parser.add_argument("--expected-commit", type=full_sha, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if not 1 <= args.workers <= 16:
        raise ValueError("--workers must be between 1 and 16")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Full audit: {args.output}")
    generation = json.loads(args.generation_audit.read_text(encoding="utf-8"))
    expected_s3 = f"s3://__OMNI_TV2V_BUCKET__/{FINAL_PREFIX}"
    if (
        generation.get("stage") != "full"
        or generation.get("pipeline_commit") != args.expected_commit
        or generation.get("s3_prefix") != expected_s3
        or generation.get("inventory_scope") != "full"
        or generation.get("stream_through") is not True
    ):
        raise ValueError("Task 402 Full generation audit identity differs")
    pipeline = CoinVEPipeline(
        GenerationConfig(
            repository_root=PIPELINE_ROOT.parents[2],
            inventory_path=args.inventory.resolve(),
            output_root=Path("/nonexistent/task402-audit-output"),
            expected_commit=args.expected_commit,
            stage="full",
            s3_prefix=expected_s3,
            profile=args.profile,
            region=args.region,
            stream_through=True,
        )
    )
    if generation.get("selected_samples") != len(pipeline.candidates):
        raise ValueError("Task 402 Full generation count differs from the eligible census")
    by_key = {item["key"]: item for item in generation.get("s3_object_records", [])}
    if len(by_key) != 4 * len(pipeline.candidates):
        raise ValueError("Task 402 Full generation object records are incomplete")
    expected_keys = {
        f"{FINAL_PREFIX}{candidate.sample_id}/{name}"
        for candidate in pipeline.candidates
        for name in FOUR_FILES
    }
    if set(by_key) != expected_keys:
        raise ValueError("Task 402 Full generation key set differs")
    listed_keys, versions, listed_bytes = inventory_prefix(pipeline.s3)
    if listed_keys != expected_keys:
        raise ValueError("Task 402 canonical Final listing differs")
    for key, record in by_key.items():
        history = versions.get(key, [])
        if (
            len(history) != 1
            or history[0].get("VersionId") != record["version_id"]
            or not history[0].get("IsLatest")
        ):
            raise ValueError(f"Task 402 Final version history differs: {key}")

    grouped: dict[str, dict[str, dict]] = {}
    for key, record in by_key.items():
        relative = key[len(FINAL_PREFIX) :]
        sample_id, separator, _ = relative.partition("/")
        if not separator:
            raise ValueError(f"Task 402 Final key has no sample directory: {key}")
        grouped.setdefault(sample_id, {})[key] = record
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        samples = list(
            pool.map(
                lambda candidate: audit_one(
                    pipeline, candidate, grouped[candidate.sample_id]
                ),
                pipeline.candidates,
            )
        )
    samples.sort(key=lambda item: int(item["candidate_index"]))
    fingerprints = [item["sample_fingerprint"] for item in samples]
    if len(fingerprints) != len(set(fingerprints)):
        raise ValueError("Task 402 Final sample fingerprints are not unique")
    sample_digest = hashlib.sha256(
        json.dumps(samples, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    result = {
        "schema_version": "task402-full-s3-audit/1",
        "status": "PASS",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "pipeline_commit": args.expected_commit,
        "source_inventory_sha256": pipeline.inventory["inventory_sha256"],
        "final_prefix": expected_s3,
        "sample_count": len(samples),
        "object_count": len(by_key),
        "payload_bytes": sum(int(item["size"]) for item in by_key.values()),
        "listed_bytes": listed_bytes,
        "instruction_count_distribution": dict(
            sorted(Counter(item["instruction_count"] for item in samples).items())
        ),
        "samples_sha256": sample_digest,
        "checks": {
            "exact_four_objects": True,
            "metadata_1_2": True,
            "ordered_publisher_prompts": True,
            "same_row_strict_pairs": True,
            "native_minimum_81_frames": True,
            "input_h264_yuv420p": True,
            "input_no_interpolation_or_padding": True,
            "target_publisher_bytes_preserved": True,
            "full_decode": True,
            "exact_version_id_sha256_readback": True,
            "one_version_per_key": True,
            "no_delete_markers": True,
            "unique_sample_fingerprints": True,
            "no_reference": True,
            "editing_model_run": False,
        },
        "samples": samples,
    }
    if result["payload_bytes"] != listed_bytes:
        raise ValueError("Task 402 Final byte totals differ")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(result, output, ensure_ascii=False, separators=(",", ":"))
        output.write("\n")
    print(json.dumps({key: value for key, value in result.items() if key != "samples"}, indent=2))


if __name__ == "__main__":
    main()
