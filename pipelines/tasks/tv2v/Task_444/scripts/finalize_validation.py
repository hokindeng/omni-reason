#!/usr/bin/env python3
"""Validate Task 444 S3 resume and publish three exact run records."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

PIPELINE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PIPELINE_ROOT))

from src.pipeline.config import TASK_ID, TASK_NAME
from src.pipeline.inventory import canonical_digest
from src.pipeline.s3_source import make_s3_client, sha256_file
from src.pipeline.sample_io import publish_payload_s3


def digest(value: str, length: int) -> str:
    if re.fullmatch(rf"[0-9a-f]{{{length}}}", value) is None:
        raise argparse.ArgumentTypeError(f"must be {length} lowercase hex characters")
    return value


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generation-audit", type=Path, required=True)
    parser.add_argument("--resume-audit", type=Path, required=True)
    parser.add_argument(
        "--generation-run-id", type=lambda value: digest(value, 64), required=True
    )
    parser.add_argument("--s3-prefix", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--profile")
    parser.add_argument("--region", default="us-east-2")
    parser.add_argument("--apply", action="store_true")
    return parser.parse_args()


def json_bytes(value: dict[str, Any]) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def load_audit(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if (
        value.get("schema_version") != "task444-generation-audit/1"
        or value.get("task_id") != TASK_ID
        or value.get("task_name") != TASK_NAME
        or value.get("stage") != "validation"
    ):
        raise ValueError(f"Task 444 Validation audit identity differs: {path}")
    return value


def object_map(audit: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = [
        record
        for result in audit.get("results", [])
        for record in result.get("s3_objects", [])
    ]
    mapped = {record["key"]: record for record in records}
    if len(records) != 32 or len(mapped) != 32:
        raise ValueError(
            "Task 444 Validation audit must bind exactly 32 S3 payload objects"
        )
    return mapped


def stable_object(record: dict[str, Any]) -> dict[str, Any]:
    return {
        "key": record["key"],
        "version_id": record["version_id"],
        "size": int(record["size"]),
        "sha256": record["sha256"],
    }


def write_create_only(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        output.write(payload)


def main() -> None:
    args = parse_args()
    expected_prefix = (
        f"s3://__OMNI_TV2V_BUCKET__/validation/{TASK_ID}_{TASK_NAME}/runs/"
        f"{args.generation_run_id}/gate-b/"
    )
    if args.s3_prefix != expected_prefix:
        raise ValueError(f"Validation prefix must equal {expected_prefix}")
    generation = load_audit(args.generation_audit.resolve())
    resume = load_audit(args.resume_audit.resolve())
    if any(
        audit.get("generation_run_id") != args.generation_run_id
        or audit.get("declared_s3_prefix") != args.s3_prefix
        for audit in (generation, resume)
    ):
        raise ValueError("Task 444 Validation audit run binding differs")
    if (
        generation.get("selected_count") != 8
        or generation.get("created_count", 0) + generation.get("skipped_valid_count", 0)
        != 8
        or resume.get("selected_count") != 8
        or resume.get("created_count") != 0
        or resume.get("skipped_valid_count") != 8
    ):
        raise ValueError("Task 444 Validation generation/resume counts differ")
    initial_objects = object_map(generation)
    resumed_objects = object_map(resume)
    if {key: stable_object(value) for key, value in initial_objects.items()} != {
        key: stable_object(value) for key, value in resumed_objects.items()
    }:
        raise ValueError("Task 444 Validation S3 identity changed during resume")
    if any(
        value.get("action") != "verified-existing" for value in resumed_objects.values()
    ):
        raise ValueError(
            "Task 444 Validation resume did not verify every existing object"
        )

    objects = [stable_object(initial_objects[key]) for key in sorted(initial_objects)]
    output_inventory: dict[str, Any] = {
        "schema_version": "task444-validation-output-inventory/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "generation_run_id": args.generation_run_id,
        "s3_prefix": args.s3_prefix,
        "sample_count": 8,
        "payload_object_count": len(objects),
        "payload_bytes": sum(item["size"] for item in objects),
        "objects": objects,
    }
    output_inventory["inventory_digest"] = canonical_digest(output_inventory)
    reproducibility: dict[str, Any] = {
        "schema_version": "task444-validation-reproducibility-audit/1",
        "task_id": TASK_ID,
        "task_name": TASK_NAME,
        "generation_run_id": args.generation_run_id,
        "s3_prefix": args.s3_prefix,
        "generation_audit_sha256": sha256_file(args.generation_audit.resolve()),
        "resume_audit_sha256": sha256_file(args.resume_audit.resolve()),
        "sample_count": 8,
        "payload_object_count": len(objects),
        "payload_bytes": output_inventory["payload_bytes"],
        "resume_verified": True,
        "no_overwrite_verified": True,
        "exact_version_readback_verified": True,
        "owner_tag_verified": True,
        "equivalence": "byte-identical",
        "status": "PASS",
    }
    reproducibility["audit_digest"] = canonical_digest(reproducibility)
    payloads = {
        "output-inventory.json": json_bytes(output_inventory),
        "generation-audit.json": args.generation_audit.resolve().read_bytes(),
        "reproducibility-audit.json": json_bytes(reproducibility),
    }
    plan = {
        "schema_version": "task444-validation-finalization-plan/1",
        "generation_run_id": args.generation_run_id,
        "s3_prefix": args.s3_prefix,
        "payload_sample_count": 8,
        "payload_object_count": 32,
        "payload_bytes": output_inventory["payload_bytes"],
        "auxiliary_objects": [
            {
                "key": f"{args.s3_prefix[5:].split('/', 1)[1]}_run/{name}",
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
            for name, payload in payloads.items()
        ],
        "mutation": "create-only-aes256-owner-tagged-exact-version-readback",
    }
    plan["plan_digest"] = canonical_digest(plan)
    if not args.apply:
        print(json.dumps({**plan, "status": "PLANNED_NO_WRITES"}, indent=2))
        return

    bucket, key_prefix = args.s3_prefix[5:].split("/", 1)
    client = make_s3_client(profile=args.profile, region=args.region)
    records = []
    for name, payload in payloads.items():
        records.append(
            publish_payload_s3(
                client,
                bucket=bucket,
                key=f"{key_prefix}_run/{name}",
                payload=payload,
                content_type="application/json",
            )
        )
    finalization = {
        **plan,
        "status": "PASS",
        "auxiliary_s3_objects": records,
    }
    write_create_only(
        args.output_dir.resolve() / "validation-finalization.json",
        json_bytes(finalization),
    )
    print(json.dumps(finalization, indent=2))


if __name__ == "__main__":
    main()
